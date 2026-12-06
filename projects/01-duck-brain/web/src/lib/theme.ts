// Colours for canvas/three.js code, read at runtime from common/web/tokens.css.
// No colour literal belongs in web/src: every value here comes from a CSS variable.

export type RfsToken = 'bg' | 'panel' | 'line' | 'dim' | 'fg' | 'muted' | 'accent' | 'bad' | 'floor-line'

/** The computed value of `--rfs-<name>`, as THREE.Color accepts it; throws if the token file isn't loaded. */
export function rfsColor(name: RfsToken, el: Element = document.documentElement): string {
  const v = getComputedStyle(el).getPropertyValue(`--rfs-${name}`).trim()
  if (!v) throw new Error(`--rfs-${name} is not defined (is tokens.css imported?)`)
  return v
}
