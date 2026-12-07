// Dissect mode: the duck at its home pose, physics paused. Explode it along its kinematic tree,
// pick a part for its card, toggle the sensor glyphs.
import type { MjData, MjModel } from '@mujoco/mujoco'
import { useEffect, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'
import { cn } from '@/lib/utils'
import { type LoadedDuck, manifest } from '@/sim/assets'
import type { MicroMeta } from '@/sim/meta'
import { loadModel, type Mujoco } from '@/sim/mujoco'
import { initOpenDuck } from '@/sim/openDuck'
import { DissectView, type OverlayState } from '@/view/dissectView'
import { Stage } from '@/view/stage'

import { Attribution } from './Attribution'
import { PartCard } from './PartCard'
import { PartsList } from './PartsList'
import { MobileTabs } from './mobile'
import { LAND_ROW, LAND_VIEW, useNarrow, VIEW_H } from './mobileUtil'
import { Senses } from './Senses'
import { Caps, Section } from './ui'

import './labHook'

const TOGGLES: { key: keyof OverlayState; label: string }[] = [
  { key: 'imu', label: 'IMU' },
  { key: 'axes', label: 'Joint axes' },
  { key: 'feet', label: 'Foot switches' },
  { key: 'labels', label: 'Labels' },
]

/** The duck at its home pose, as the Python port starts it (ducks/open_duck.py; Microduck:
 *  MicroduckSim's init, base at trunk_z0, joints at HOME), then mj_forward so every body pose is
 *  computed. Physics stays paused. */
function homePose(mj: Mujoco, duck: LoadedDuck): { model: MjModel; data: MjData } {
  const model = loadModel(mj, duck.root, duck.entry)
  if (duck.duck === 'micro') {
    const c = (duck.meta as unknown as MicroMeta).control
    const data = new mj.MjData(model)
    const q = data.qpos as Float64Array
    q.set([0, 0, c.trunk_z0, 1, 0, 0, 0], 0)
    duck.meta.joints.forEach((j, i) => (q[j.qposadr] = c.home_f32[i]))
    mj.mj_forward(model, data)
    return { model, data }
  }
  const { data } = initOpenDuck(mj, model)
  mj.mj_forward(model, data)
  return { model, data }
}

export function Dissect({ mj, duck, intro = false }: { mj: Mujoco; duck: LoadedDuck; intro?: boolean }) {
  const meta = duck.meta
  const host = useRef<HTMLDivElement>(null)
  const labelHost = useRef<HTMLDivElement>(null)
  const view = useRef<DissectView | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const [hovered, setHovered] = useState<number | null>(null)
  const [explode, setExplode] = useState(0)
  const [overlays, setOverlays] = useState<OverlayState>({ imu: true, axes: true, feet: true, labels: true })
  const narrow = useNarrow()
  const [tab, setTab] = useState('parts') // phone: the section below the view
  const body = useMemo(() => meta.bodies.find((b) => b.id === selected) ?? null, [meta, selected])
  const latest = useRef({ selected, explode, overlays })
  useEffect(() => {
    latest.current = { selected, explode, overlays }
  })

  useEffect(() => {
    const el = host.current
    const lh = labelHost.current
    if (!el || !lh) return
    const { model, data } = homePose(mj, duck)
    const stage = new Stage(el)
    const v = new DissectView(stage, lh, mj, model, data, meta, {
      onHover: setHovered,
      onSelect: (id) => {
        setSelected(id)
        if (id !== null) setTab('parts') // phone: a part picked on the duck opens its card
      },
    })
    view.current = v
    const now = latest.current // a re-created view starts from the panel's state
    v.setOverlays(now.overlays)
    v.setSelected(now.selected)
    v.setExplode(now.explode / 100)
    return () => {
      view.current = null
      v.dispose()
      stage.dispose()
      data.delete()
      model.delete()
    }
  }, [mj, duck, meta])

  useEffect(() => view.current?.setSelected(selected), [selected])
  useEffect(() => view.current?.setExplode(explode / 100), [explode])
  useEffect(() => view.current?.setOverlays(overlays), [overlays])
  useEffect(() => view.current?.setHover(hovered), [hovered])

  useEffect(() => {
    window.__lab = {
      status: 'ready',
      mode: 'dissect',
      explode,
      selected: body?.name ?? null,
      settled: () => view.current?.idle ?? false,
    }
  }, [explode, body])

  const introSection = intro && (
    <section className="border-b border-l-2 border-border border-l-primary px-4 py-3" data-testid="intro">
      <p className="text-[13px] leading-relaxed text-foreground">
        Project 01's two ducks, live in your browser: MuJoCo compiled to WebAssembly, each duck's published policy in the loop. Take one apart here, move its servos in Puppet, walk it in Walk,
        or run both side by side.
      </p>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] uppercase tracking-[var(--rfs-tracking)]">
        {(['micro', 'open'] as const).map((d) => (
          <a key={d} href={`#${d}-dissect`} className={d === duck.duck ? 'text-foreground' : 'text-muted-foreground hover:text-foreground'}>
            {manifest.ducks[d]?.label ?? d}
          </a>
        ))}
        <a href="#compare" className="text-muted-foreground hover:text-foreground">
          Compare
        </a>
      </div>
    </section>
  )
  const viewSection = (
    <Section title="View">
      <div className="flex items-center gap-3">
        <span className="w-16 text-[13px] text-foreground">Explode</span>
        <Slider value={[explode]} min={0} max={100} step={1} onValueChange={(v) => setExplode(v[0])} aria-label="Explode" className="flex-1" />
        <span className="w-10 text-right font-mono text-[13px] text-foreground" data-testid="explode-value">
          {explode}%
        </span>
      </div>
      <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2">
        {TOGGLES.map((t) => (
          <label key={t.key} className="flex cursor-pointer items-center justify-between gap-2 text-[13px] text-foreground">
            {t.key === 'feet' && !meta.feet_sensed ? 'Foot contact (sim)' : t.label}
            <Switch size="sm" data-toggle={t.key} checked={overlays[t.key]} onCheckedChange={(on) => setOverlays((s) => ({ ...s, [t.key]: on }))} />
          </label>
        ))}
      </div>
    </Section>
  )
  const partsList = <PartsList meta={meta} selected={selected} hovered={hovered} onSelect={setSelected} onHover={(id) => setHovered(id)} />
  const openCredit = duck.duck !== 'micro' && <p className="px-4 py-3 font-mono text-[10px] leading-relaxed text-muted-foreground">{meta.attribution}</p>
  const phoneTabs = [
    {
      id: 'parts',
      label: 'Parts',
      content: (
        <>
          {introSection}
          <PartCard meta={meta} body={body} />
          {partsList}
        </>
      ),
    },
    { id: 'view', label: 'View', content: viewSection },
    {
      id: 'senses',
      label: 'Senses',
      content: (
        <>
          <Senses meta={meta} />
          {openCredit}
        </>
      ),
    },
  ]

  return (
    <div className={cn('flex min-h-0 flex-1 flex-col min-[900px]:flex-row', LAND_ROW)}>
      <div className={cn('relative h-[58svh] shrink-0 overflow-hidden min-[900px]:h-auto min-[900px]:flex-[65]', VIEW_H, LAND_VIEW)}>
        <div ref={host} className="absolute inset-0" />
        <div ref={labelHost} className="pointer-events-none absolute inset-0" />
        <div className="pointer-events-none absolute top-3 left-4">
          <Caps>home pose · physics paused</Caps>
          {narrow && body && <div className="mt-1 font-mono text-[12px] text-foreground">{body.label}</div>}
        </div>
        <Button variant="ghost" size="sm" className="absolute top-1.5 right-2 font-mono text-[11px] uppercase tracking-[var(--rfs-tracking)] text-muted-foreground" onClick={() => view.current?.resetCamera()}>
          Reset view
        </Button>
        {duck.duck === 'micro' && <Attribution meta={meta as unknown as MicroMeta} />}
      </div>

      {narrow ? (
        <MobileTabs tab={tab} onTab={setTab} tabs={phoneTabs} />
      ) : (
      <aside className="min-h-0 border-t border-border min-[900px]:flex-[35] min-[900px]:overflow-y-auto min-[900px]:border-t-0 min-[900px]:border-l">
        {introSection}
        {viewSection}
        <PartCard meta={meta} body={body} />
        {partsList}
        <Senses meta={meta} />
        {openCredit}
      </aside>
      )}
    </div>
  )
}
