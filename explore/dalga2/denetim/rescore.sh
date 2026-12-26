X=output/exam_test; cp $X/data/cache/pipeline/*coco[0-4]* data/cache/pipeline/; cp $X/explore/combined/out/*_coco[0-4]* explore/combined/out/; cp $X/data/cache/learned/tag_coco[0-4].npz data/cache/learned/; cp $X/data/cache/learned/rival/tag_coco[0-4].npz data/cache/learned/rival/
LCR_DEVICE=cpu .venv/bin/python explore/learned/exam.py coco
