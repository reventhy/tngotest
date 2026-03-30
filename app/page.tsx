'use client'

import dynamic from 'next/dynamic'

const ObjectTracker = dynamic(() => import('./ObjectTracker'), { ssr: false })

export default function Page() {
  return <ObjectTracker />
}
