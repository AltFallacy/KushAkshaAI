# Dataset Manager & `fns.py` Migration Comparison

`orangecv.datasets` provides the headless, GUI-independent dataset backend, and `kushaksha_ide.modules.dataset_manager.DatasetManagerWidget` exposes these workflows safely with preview, confirmation dialogs, background execution (`JobManager`), and cancellation.

## Legacy `fns.py` Comparison Table

| Legacy `fns.py` Functionality | OrangeCV Implementation (`orangecv.datasets`) | Dataset Manager UI Exposure | Notes / Improvements |
| :--- | :--- | :--- | :--- |
| Directory setup / YOLO YAML | `create_dataset_structure`, `save_data_yaml`, `load_data_yaml` | **New Dataset Structure...** & **data.yaml** tab | Supports `val`/`valid`, optional `test`, inline class editor |
| Dataset health / missing / orphan checks | `validate_dataset` (`DatasetHealthReport`) | **Health & Stats** tab | Added corrupt image check, invalid class IDs, format & dimension distributions, class bar chart |
| Train/Val/Test splitting | `reorganize_dataset_split` | **Split Dataset** tab | Added reproducible seed, `stratified` mode, `group_separator` anti-leakage, `overwrite=False` default, async Cancel |
| Conditional class sampling | `conditional_sample_copy` | **Copy / Move / Sample** tab | Added `overwrite=False` safety and seed control |
| Copy / Move matched pairs | `copy_images_and_labels`, `move_images_and_labels` | **Copy / Move / Sample** tab | Explicit Copy vs Move buttons; mandatory confirmation dialog for destructive Move |
| Merge datasets | `merge_datasets` | **Modify & Convert** tab | Supports stem collision prefixing and `overwrite=False` |
| Filter by class / unannotated | `filter_dataset` | **Modify & Convert** tab | Keep selected class IDs and optionally drop unannotated images |
| Class remapping / removal | `remap_dataset_classes` | **Modify & Convert** tab | Uses `TaxonomyMap` + `remove_classes`; confirms in-place overwrite |
| Delete specific stems | `remove_images_and_labels` | **Modify & Convert** tab | Mandatory confirmation dialog before deleting image/label files |
| Duplicate image detection | `find_duplicate_images` | **Health & Stats** tab | SHA-256 content-based grouping via async `JobManager` |
| Format conversion | `yolo_to_coco_json`, `coco_json_to_yolo` | **Modify & Convert** tab | Bidirectional YOLO TXT <-> COCO JSON conversion |
| Dataset browsing | `read_image`, `load_yolo_labels`, `draw_bbox`, `draw_polygon` | **Browse & Preview** tab | Paged (50/page) lazy loader; never loads entire dataset into RAM |
