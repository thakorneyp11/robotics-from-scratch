// HTML labels over the 3D view, with leader lines, as the README's sensor_map.png lays them out:
// two columns outside the duck's projected silhouette. Anchors left of the duck's centre get a
// label in the left column, the rest in the right one (a full column hands its innermost anchors
// to the other); within a column labels keep their anchors' screen order and are pushed apart so
// none overlap. Imperative (one DOM node per label, moved every frame), so React never re-renders
// per frame.

export interface Placed {
  id: string
  side: 'left' | 'right'
  y: number // label centre, px
}

export interface ColumnInput {
  id: string
  x: number // anchor, px
  y: number
}

/** Push sorted centres apart: at least `gap` px, inside [top, bottom] while they fit. */
function spread(ys: number[], gap: number, top: number, bottom: number): number[] {
  const out = ys.slice()
  for (let i = 0; i < out.length; i++) out[i] = Math.max(out[i], i ? out[i - 1] + gap : top) // push down
  for (let i = out.length - 1; i >= 0; i--) out[i] = Math.min(out[i], i < out.length - 1 ? out[i + 1] - gap : bottom) // then up
  for (let i = 0; i < out.length; i++) out[i] = Math.max(out[i], top + i * gap) // too many: overflow downwards
  return out
}

/** Assign sides and spread labels vertically: at least `gap` px apart, inside [top, bottom]. */
export function spreadLabels(items: ColumnInput[], centreX: number, gap: number, top: number, bottom: number): Placed[] {
  const cap = Math.max(1, Math.floor((bottom - top) / gap) + 1)
  const left = items.filter((it) => it.x < centreX)
  const right = items.filter((it) => it.x >= centreX)
  // a column over capacity hands its anchors nearest the centre to the other column
  const byInner = (a: ColumnInput, b: ColumnInput) => Math.abs(a.x - centreX) - Math.abs(b.x - centreX)
  while (left.length > cap && right.length < cap) right.push(left.sort(byInner).shift()!)
  while (right.length > cap && left.length < cap) left.push(right.sort(byInner).shift()!)
  const out: Placed[] = []
  for (const [side, col] of [['left', left], ['right', right]] as const) {
    col.sort((a, b) => a.y - b.y)
    const ys = spread(
      col.map((it) => it.y),
      gap,
      top,
      bottom,
    )
    col.forEach((it, i) => out.push({ id: it.id, side, y: ys[i] }))
  }
  return out
}

export interface LabelSpec {
  id: string
  text: string
  tone: 'fg' | 'muted' | 'accent'
  leader: boolean // false: a small tag centred on its anchor (IMU axis letters)
}

interface LabelNode {
  el: HTMLDivElement
  line: SVGLineElement | null
  dot: SVGCircleElement | null
  spec: LabelSpec
}

/** Where labels may go: the view minus the captions along its top and bottom edges. */
export interface LabelBounds {
  top: number // px kept clear at the top (corner captions, buttons)
  bottom: number // px kept clear at the bottom (attribution)
}

const SVG = 'http://www.w3.org/2000/svg'
const LABEL_H = 18 // px, one label row
const ROW_GAP = 4 // px between rows
const MARGIN = 12 // px from the view's left and right edges
const GAP = 24 // px between the duck and a label column

export class LabelLayer {
  private readonly host: HTMLElement
  private readonly svg: SVGSVGElement
  private readonly nodes = new Map<string, LabelNode>()
  private bounds: LabelBounds = { top: 40, bottom: 12 }

  constructor(host: HTMLElement) {
    this.host = host
    this.svg = document.createElementNS(SVG, 'svg')
    this.svg.setAttribute('class', 'pointer-events-none absolute inset-0 h-full w-full overflow-visible')
    host.appendChild(this.svg)
  }

  setBounds(b: LabelBounds): void {
    this.bounds = b
  }

  /** Make the DOM match `specs` (added, removed or restyled labels). */
  set(specs: LabelSpec[]): void {
    const keep = new Set(specs.map((s) => s.id))
    for (const [id, n] of this.nodes) {
      if (keep.has(id)) continue
      n.el.remove()
      n.line?.remove()
      n.dot?.remove()
      this.nodes.delete(id)
    }
    for (const spec of specs) {
      let n = this.nodes.get(spec.id)
      if (!n) {
        const el = document.createElement('div')
        el.dataset.label = spec.id
        this.host.appendChild(el)
        const line = spec.leader ? document.createElementNS(SVG, 'line') : null
        const dot = spec.leader ? document.createElementNS(SVG, 'circle') : null
        if (line && dot) this.svg.append(line, dot)
        n = { el, line, dot, spec }
        this.nodes.set(spec.id, n)
      }
      const toneText = spec.tone === 'muted' ? 'text-muted-foreground' : 'text-foreground'
      const size = spec.leader ? 'text-[11px]' : 'text-[10px] text-muted-foreground'
      n.el.className = `pointer-events-none absolute left-0 top-0 whitespace-nowrap font-mono uppercase leading-none tracking-[var(--rfs-tracking)] ${size} ${spec.leader ? toneText : ''}`
      if (n.el.textContent !== spec.text) n.el.textContent = spec.text
      const stroke = spec.tone === 'accent' ? 'var(--rfs-accent)' : spec.tone === 'fg' ? 'var(--rfs-muted)' : 'var(--rfs-dim)'
      // CSS variables resolve in style properties, not in SVG presentation attributes
      if (n.line) {
        n.line.style.stroke = stroke
        n.line.style.strokeWidth = '1'
      }
      if (n.dot) {
        n.dot.style.fill = stroke
        n.dot.setAttribute('r', '2')
      }
      n.spec = spec
    }
  }

  /** Position every label for this frame. `anchors` maps id -> screen point (null: hidden);
   *  `span` is the duck's horizontal extent on screen: the label columns sit just outside it,
   *  and a label that cannot (a narrow view, a long label) is clamped into the view and gets a
   *  BG backing where it lies over the duck. */
  layout(
    anchors: Map<string, { x: number; y: number } | null>,
    width: number,
    height: number,
    span?: { minX: number; maxX: number },
  ): void {
    const lead: ColumnInput[] = []
    const widths = new Map<string, number>()
    let minX = Infinity
    let maxX = -Infinity
    for (const [id, n] of this.nodes) {
      const p = anchors.get(id)
      const show = !!p && p.x > -50 && p.x < width + 50 && p.y > -50 && p.y < height + 50
      n.el.style.display = show ? '' : 'none'
      if (n.line) n.line.style.display = show ? '' : 'none'
      if (n.dot) n.dot.style.display = show ? '' : 'none'
      if (!show || !p) continue
      if (!n.spec.leader) continue
      lead.push({ id, x: p.x, y: p.y })
      minX = Math.min(minX, p.x)
      maxX = Math.max(maxX, p.x)
    }
    // read every width first, then write: one reflow per frame (fonts may land after the first)
    for (const [id, n] of this.nodes) if (n.el.style.display !== 'none') widths.set(id, n.el.offsetWidth)
    for (const [id, n] of this.nodes) {
      const p = anchors.get(id)
      if (n.spec.leader || !p || n.el.style.display === 'none') continue
      n.el.style.transform = `translate(${Math.round(p.x - (widths.get(id) ?? 0) / 2)}px, ${Math.round(p.y - 5)}px)`
    }
    if (!lead.length) return
    const sMin = Math.min(minX, span?.minX ?? minX)
    const sMax = Math.max(maxX, span?.maxX ?? maxX)
    const centre = (sMin + sMax) / 2
    const top = this.bounds.top + LABEL_H / 2
    const bottom = height - this.bounds.bottom - LABEL_H / 2
    const placed = spreadLabels(lead, centre, LABEL_H + ROW_GAP, top, bottom)
    for (const p of placed) {
      const n = this.nodes.get(p.id)!
      const a = anchors.get(p.id)!
      const w = widths.get(p.id) ?? 0
      // the column edge just outside the duck, then this label clamped into the view
      let lx = p.side === 'left' ? sMin - GAP - w : sMax + GAP
      lx = Math.max(MARGIN, Math.min(width - MARGIN - w, lx))
      const over = lx < sMax && lx + w > sMin // the label lies over the duck
      n.el.classList.toggle('bg-background/85', over)
      n.el.style.transform = `translate(${Math.round(lx)}px, ${Math.round(p.y - 6)}px)`
      // the leader meets the label's nearest side and never runs through its text
      let ex: number
      let ey = p.y
      if (a.x < lx - 4) ex = lx - 4
      else if (a.x > lx + w + 4) ex = lx + w + 4
      else {
        ex = a.x
        ey = a.y < p.y ? p.y - 9 : p.y + 9
      }
      n.line!.setAttribute('x1', String(a.x))
      n.line!.setAttribute('y1', String(a.y))
      n.line!.setAttribute('x2', String(ex))
      n.line!.setAttribute('y2', String(ey))
      n.dot!.setAttribute('cx', String(a.x))
      n.dot!.setAttribute('cy', String(a.y))
    }
  }

  dispose(): void {
    for (const n of this.nodes.values()) n.el.remove()
    this.svg.remove()
    this.nodes.clear()
  }
}
