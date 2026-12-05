import { lazy, Suspense, useState } from 'react'

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'

// lazy: MuJoCo WASM and three.js load only when the tab opens, in their own chunk
const Spike = lazy(() => import('@/spike/Spike'))

type Tab = 'lab' | 'spike'

export default function App() {
  const [tab, setTab] = useState<Tab>(() => (window.location.hash === '#spike' ? 'spike' : 'lab'))

  return (
    <div className="flex h-svh flex-col">
      <header className="flex items-baseline gap-4 border-b border-border px-4 py-3">
        <h1 className="text-lg font-semibold">Duck Lab</h1>
        <span className="font-mono text-xs uppercase tracking-widest text-muted-foreground">
          01 · duck-brain · live mujoco
        </span>
      </header>
      <Tabs
        value={tab}
        onValueChange={(v) => {
          setTab(v as Tab)
          window.location.hash = v
        }}
        className="flex min-h-0 flex-1 flex-col gap-0"
      >
        <TabsList className="mx-4 mt-2">
          <TabsTrigger value="lab">Lab</TabsTrigger>
          <TabsTrigger value="spike">Spike</TabsTrigger>
        </TabsList>
        <TabsContent value="lab" className="p-4">
          <Card className="max-w-xl">
            <CardHeader>
              <CardTitle>Two ducks, one physics engine</CardTitle>
              <CardDescription>The lab panels land here. The Spike tab runs Open Duck in MuJoCo WASM.</CardDescription>
            </CardHeader>
            <CardContent />
          </Card>
        </TabsContent>
        <TabsContent value="spike" className="min-h-0 flex-1">
          <Suspense fallback={<p className="p-4 font-mono text-xs text-muted-foreground">loading mujoco…</p>}>
            {tab === 'spike' && <Spike />}
          </Suspense>
        </TabsContent>
      </Tabs>
    </div>
  )
}
