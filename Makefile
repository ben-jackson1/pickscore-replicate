SHELL := /bin/bash
.ONESHELL:

.PHONY: download-weights predict build push

download-weights:
	python script/download_weights.py

predict:
	cog predict \
		-i prompt="Snow-covered peak of Mount Everest rising above the Himalayas at sunrise, dramatic golden light illuminating sharp ridges." \
		-i image_1=@examples/1.webp \
		-i image_2=@examples/2.webp \
		-i image_3=@examples/3.webp

build:
	cog build

push:
	@if [ -z "$(MODEL)" ]; then \
		echo "Usage: make push MODEL=<owner/name>"; \
		exit 1; \
	fi
	cog push r8.im/$(MODEL)
