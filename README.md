# PickScore Replicate

Replicate Cog wrapper for [`yuvalkirstain/PickScore_v1`](https://huggingface.co/yuvalkirstain/PickScore_v1).

It ranks 2-8 candidate images against a prompt and returns:

- raw `scores`
- normalized `probabilities`
- `best_index`

Run this model on Replicate:

- [`ben-jackson1/pickscore-v1` on Replicate](https://replicate.com/ben-jackson1/pickscore-v1)

## API

Inputs:

- `prompt: string`
- `image_1: file`
- `image_2: file`
- `image_3: file | null`
- `image_4: file | null`
- `image_5: file | null`
- `image_6: file | null`
- `image_7: file | null`
- `image_8: file | null`

Output:

```json
{
  "scores": [17.231501, 18.004732],
  "probabilities": [0.315776, 0.684224],
  "best_index": 1,
  "image_count": 2
}
```

## Model Sources

- PickScore model: [`yuvalkirstain/PickScore_v1`](https://huggingface.co/yuvalkirstain/PickScore_v1)
- Upstream repo: [`yuvalkirstain/pickscore`](https://github.com/yuvalkirstain/pickscore)

## Quick Start

Requirements:

- [`replicate` CLI](https://replicate.com/docs/reference/cli)

Run the public model:

```bash
replicate run ben-jackson1/pickscore-v1 \
  -i prompt="Snow-covered peak of Mount Everest rising above the Himalayas at sunrise, dramatic golden light illuminating sharp ridges." \
  -i image_1=@examples/1.webp \
  -i image_2=@examples/2.webp \
  -i image_3=@examples/3.webp
```

## Publish

Requirements:

- [`cog`](https://replicate.com/docs/guides/push-a-model)
- Docker

Login to Replicate:

```bash
cog login
```

Push the model:

```bash
make push MODEL=<your-username>/pickscore-v1
```

## Local Development

Optional: run the model locally with Cog.

```bash
cog predict \
  -i prompt="cinematic photo of a lighthouse in a storm" \
  -i image_1=@examples/1.webp \
  -i image_2=@examples/2.webp \
  -i image_3=@examples/3.webp
```

## Development

Optional: prefetch model weights locally.

```bash
make download-weights
```
