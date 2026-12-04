"""Minimal nvdiffrast mesh renderer used to turn FLAME animations into videos."""

import importlib
import sys

import numpy as np
import nvdiffrast.torch as dr
import torch


def _patch_nvdiffrast_plugin_loader() -> None:
    """Make nvdiffrast <= 0.3.3 work with torch >= 2.9.

    nvdiffrast builds its plugin with ``torch.utils.cpp_extension.load`` and then
    imports it by name, which newer torch no longer makes importable. On failure,
    add the build directory to ``sys.path``, refresh the import caches and retry.
    """
    from nvdiffrast.torch import ops

    original = ops._get_plugin
    if getattr(original, "_toktalk_patched", False):
        return

    def _get_plugin(gl=False):
        try:
            return original(gl=gl)
        except ModuleNotFoundError:
            from torch.utils import cpp_extension

            name = "nvdiffrast_plugin" + ("_gl" if gl else "")
            build_dir = cpp_extension._get_build_directory(name, False)
            if build_dir not in sys.path:
                sys.path.append(build_dir)
            importlib.invalidate_caches()
            ops._cached_plugin[gl] = importlib.import_module(name)
            return ops._cached_plugin[gl]

    _get_plugin._toktalk_patched = True
    ops._get_plugin = _get_plugin


_patch_nvdiffrast_plugin_loader()


class NvdiffrastMeshRenderer:
    def __init__(self, width: int = 512, height: int = 512, device: str = 'cuda'):
        """
        Initialize the Nvdiffrast mesh renderer.

        Args:
            width: Output image width
            height: Output image height
            device: Device to use ('cuda' or 'cpu', but 'cuda' is highly recommended)
        """
        self.width = width
        self.height = height
        self.device = device

        # Prefer the CUDA rasterizer (no OpenGL/EGL needed on headless nodes).
        try:
            self.glctx = dr.RasterizeCudaContext(device=device)
        except Exception:  # noqa: BLE001 - fall back to OpenGL when CUDA raster is unavailable
            self.glctx = dr.RasterizeGLContext(device=device)

    def setup_camera(self, distance: float = 3.0, elevation: float = 0.0, azimuth: float = 0.0):
        """
        Setup camera parameters for rendering.

        Args:
            distance: Distance from object
            elevation: Elevation angle in degrees
            azimuth: Azimuth angle in degrees
        """
        # Convert angles to radians
        elev_rad = np.radians(elevation)
        azim_rad = np.radians(azimuth)

        # Camera position in spherical coordinates
        x = distance * np.cos(elev_rad) * np.sin(azim_rad)
        y = distance * np.sin(elev_rad)
        z = distance * np.cos(elev_rad) * np.cos(azim_rad)

        # Create view matrix (looking at origin)
        eye = torch.tensor([x, y, z], dtype=torch.float32, device=self.device)
        at = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=self.device)

        # Compute view matrix
        self.view_matrix = self._look_at(eye, at, up)

        # Projection matrix (perspective)
        fov = 45.0
        aspect = self.width / self.height
        near, far = 0.1, 100.0
        self.proj_matrix = self._perspective(fov, aspect, near, far)

        # Combined MVP matrix
        self.mvp = torch.matmul(self.proj_matrix, self.view_matrix)

    def _look_at(self, eye, at, up):
        """Create a look-at view matrix."""
        f = torch.nn.functional.normalize(at - eye, dim=0)
        s = torch.nn.functional.normalize(torch.linalg.cross(f, up), dim=0)
        u = torch.linalg.cross(s, f)

        view = torch.zeros(4, 4, dtype=torch.float32, device=self.device)
        view[0, :3] = s
        view[1, :3] = u
        view[2, :3] = -f
        view[3, 3] = 1.0
        view[0, 3] = -torch.dot(s, eye)
        view[1, 3] = -torch.dot(u, eye)
        view[2, 3] = torch.dot(f, eye)

        return view

    def _perspective(self, fov, aspect, near, far):
        """Create a perspective projection matrix."""
        fov_rad = np.radians(fov)
        f = 1.0 / np.tan(fov_rad / 2.0)

        proj = torch.zeros(4, 4, dtype=torch.float32, device=self.device)
        proj[0, 0] = f / aspect
        proj[1, 1] = f
        proj[2, 2] = (far + near) / (near - far)
        proj[2, 3] = (2 * far * near) / (near - far)
        proj[3, 2] = -1.0

        return proj

    def render_frame(self, vertices: np.ndarray, faces: np.ndarray,
                    vertex_colors: np.ndarray | None = None) -> np.ndarray:
        """
        Render a single frame.

        Args:
            vertices: Vertex positions (V, 3)
            faces: Face indices (F, 3)
            vertex_colors: Vertex colors (V, 3), optional. If None, uses default lighting.

        Returns:
            Rendered image as numpy array (H, W, 3) in range [0, 255]
        """
        # Convert to torch tensors
        vertices_torch = torch.from_numpy(vertices.astype(np.float32)).to(self.device)
        faces_torch = torch.from_numpy(faces.astype(np.int32)).to(self.device)

        # Add batch dimension
        vertices_torch = vertices_torch.unsqueeze(0)  # (1, V, 3)

        # Transform vertices to clip space
        vertices_homo = torch.cat([
            vertices_torch,
            torch.ones(1, vertices_torch.shape[1], 1, device=self.device)
        ], dim=2)  # (1, V, 4)

        vertices_clip = torch.matmul(vertices_homo, self.mvp.T)  # (1, V, 4)

        # Rasterize
        rast, rast_db = dr.rasterize(
            self.glctx, vertices_clip, faces_torch,
            resolution=[self.height, self.width]
        )
        # Handle vertex colors or compute simple lighting
        if vertex_colors is not None:
            colors_torch = torch.from_numpy(vertex_colors.astype(np.float32)).to(self.device)
            colors_torch = colors_torch.unsqueeze(0)  # (1, V, 3)
        else:
            # Simple lighting based on vertex normals
            colors_torch = self._compute_vertex_lighting(vertices_torch, faces_torch.to(torch.int64))

        # Interpolate colors
        color_image, _ = dr.interpolate(colors_torch, rast, faces_torch)

        # Apply antialiasing
        color_image = dr.antialias(color_image, rast, vertices_clip, faces_torch)

        # Convert to numpy and scale to [0, 255]
        image = color_image[0].cpu().numpy()  # Remove batch dimension
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)

        return image

    def _compute_vertex_lighting(self, vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
        """
        Compute simple vertex lighting based on normals.

        Args:
            vertices: Vertex positions (1, V, 3)
            faces: Face indices (F, 3)

        Returns:
            Vertex colors (1, V, 3)
        """
        # Compute face normals
        v0 = vertices[0, faces[:, 0]]  # (F, 3)
        v1 = vertices[0, faces[:, 1]]  # (F, 3)
        v2 = vertices[0, faces[:, 2]]  # (F, 3)

        face_normals = torch.cross(v1 - v0, v2 - v0, dim=1)  # (F, 3)
        face_normals = torch.nn.functional.normalize(face_normals, dim=1)

        # Accumulate face normals to vertices
        vertex_normals = torch.zeros_like(vertices[0])  # (V, 3)
        vertex_counts = torch.zeros(vertices.shape[1], device=self.device)

        for i in range(3):
            vertex_normals.scatter_add_(0, faces[:, i:i+1].expand(-1, 3), face_normals)
            vertex_counts.scatter_add_(0, faces[:, i], torch.ones_like(faces[:, i], dtype=torch.float32))

        # Average normals
        vertex_normals = vertex_normals / (vertex_counts.unsqueeze(1) + 1e-8)
        vertex_normals = torch.nn.functional.normalize(vertex_normals, dim=1)

        # Simple lighting (light from above and front)
        light_dir = torch.tensor([0.0, 0.5, 1.0], device=self.device)
        light_dir = torch.nn.functional.normalize(light_dir, dim=0)

        # Lambertian shading
        lambertian = torch.clamp(torch.sum(vertex_normals * light_dir, dim=1), 0.2, 1.0)

        # Convert to RGB (grayish color)
        base_color = torch.tensor([0.8, 0.8, 0.9], device=self.device)
        colors = lambertian.unsqueeze(1) * base_color.unsqueeze(0)

        return colors.unsqueeze(0)  # Add batch dimension
