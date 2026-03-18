import open3d as o3d

pcd = o3d.io.read_point_cloud("") #put open3d ply result file path

o3d.visualization.draw_geometries([pcd])