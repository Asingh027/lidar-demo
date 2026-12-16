# LiDAR + camera demo

Static 3D viewer of drives processed by an offline LiDAR/camera obstacle pipeline (RANSAC ground removal, DBSCAN
boxes, YOLO detections with LiDAR distances, cost grid). Served at https://neetium.com/lidar-demo/.

Clips: KITTI drives 0005 and 0091 (city road), a CARLA Town07 cornfield road (simulated, Burro-like 32-beam LiDAR at 1.1 m), CitrusFarm 06_14B (citrus orchard rows, VLP-16 on a Jackal robot),
FieldSAFE (grass field with people, HDL-32E on a tractor), and a CARLA Town07 hill climb with a steep bank exported twice: one flat
RANSAC ground plane (the climb becomes phantom obstacles) and the hill-following grid ground of the burro_like profile.

## Data credits and licences

The files under `data/` are derived from these datasets (downsampled point clouds, re-encoded camera frames,
pipeline outputs) and are shared under the same licences:

- KITTI raw: A. Geiger, P. Lenz, C. Stiller, R. Urtasun, "Vision meets Robotics: The KITTI Dataset", IJRR 2013.
  CC BY-NC-SA 3.0. https://www.cvlibs.net/datasets/kitti/
- CitrusFarm: H. Teng, Y. Wang, X. Song, K. Karydis, "Multimodal Dataset for Localization, Mapping and Crop
  Monitoring in Citrus Tree Farms", ISVC 2023. CC BY-SA 4.0. https://ucr-robotics.github.io/Citrus-Farm-Dataset/
- FieldSAFE: M. F. Kragh et al., "FieldSAFE: Dataset for Obstacle Detection in Agriculture", Sensors 17(11), 2579,
  2017. CC BY-NC-SA 4.0. https://vision.eng.au.dk/fieldsafe/
- CARLA simulator 0.9.16 (Town07): code MIT licence, assets CC-BY. https://carla.org
