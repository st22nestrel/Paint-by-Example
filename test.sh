export PYTHONPATH=/home/timotej/Documents/work/foocus/Paint-by-Example-newer-torch:$PYTHONPATH
export PYTHONPATH=/home/timotej/Documents/work/foocus/Paint-by-Example-newer-torch/.venv/lib/python3.11/site-packages:$PYTHONPATH
export PYTHONPATH=/home/timotej/Documents/work/foocus/Paint-by-Example-newer-torch/src/clip:$PYTHONPATH
export PYTHONPATH=/home/timotej/Documents/work/foocus/Paint-by-Example-newer-torch/src/taming-transformers:$PYTHONPATH
export PYTHONPATH=$(pwd):$PYTHONPATH

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Running test 1..."
mkdir -p results
python scripts/inference.py \
--plms --outdir results \
--config configs/v1.yaml \
--ckpt checkpoints/model.ckpt \
--image_path examples/image/example_1.png \
--mask_path examples/mask/example_1.png \
--reference_path examples/reference/example_1.jpg \
--seed 321 \
--scale 5 \
--verbose

python scripts/inference.py \
--plms --outdir results \
--config configs/v1.yaml \
--ckpt checkpoints/model.ckpt \
--image_path examples/image/example_2.png \
--mask_path examples/mask/example_2.png \
--reference_path examples/reference/example_2.jpg \
--seed 5876 \
--scale 5

python scripts/inference.py \
--plms --outdir results \
--config configs/v1.yaml \
--ckpt checkpoints/model.ckpt \
--image_path examples/image/example_3.png \
--mask_path examples/mask/example_3.png \
--reference_path examples/reference/example_3.jpg \
--seed 5065 \
--scale 5
