# Security

## Where the secrets are

- **R2 upload key.** The only credential the deploy needs. It sits on the maintainer's machine in `~/.config/rfs/r2.env` (mode 600), outside the repo. It is an R2 API token scoped to the one bucket (`rfs-assets`, object read and write) and it expires. `make upload-assets` reads it; nothing else does.
- **Vercel.** Connected through Vercel's GitHub App. There is no Vercel token in the repo or in GitHub.
- **GitHub Actions.** No secrets are stored there.
- **`VITE_*` variables are public by design.** Vite inlines them into the JavaScript every visitor downloads. They hold URLs, never secrets.

`make secrets` runs [gitleaks](https://github.com/gitleaks/gitleaks) over the full history and the working tree. `make hooks` turns on a pre-commit hook that runs it on staged changes.

## Reporting a problem

Please report a vulnerability privately through GitHub: the repository's **Security** tab, then **Report a vulnerability** (a private security advisory). Please don't open a public issue for it.
