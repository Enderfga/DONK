<p align="center">
  <img src="public/brand/donk-logo-light.png" width="240"/>
</p>

<h1 align="center">DONK: Multiplayer World Models with Generative World State</h1>

<p align="center">
  🌐 <a href="https://enderfga.cn/DONK">Project Page</a> •
  💻 <a href="https://github.com/Enderfga/DONK">Code</a> •
  🤗 <a href="https://huggingface.co/Enderfga/DONK">Weights</a>
</p>

Source of the DONK project page (`page` branch). Training, inference, and Rocket League evaluation clip lists are on `main`.

## Build

```bash
npm ci
npm run dev      # http://localhost:4321/DONK
npm run build    # static site in dist/
```

- Text and numbers: `src/data/` (`paper.json`, `results.json`, `teaser_anim.json`, `method_anim.json`).
- Videos: loaded from `page/` in the [Hugging Face repository](https://huggingface.co/Enderfga/DONK) (or `PUBLIC_MEDIA_BASE`).
- Deploy: `.github/workflows/deploy.yml` builds and publishes with GitHub Pages on push to this branch.

## License

Code: Apache-2.0 (`LICENSE`). Fonts: SIL Open Font License. Weights: CC BY-NC-SA 4.0, see the [weights repository](https://huggingface.co/Enderfga/DONK). The layout started from the ORBIA project page.
