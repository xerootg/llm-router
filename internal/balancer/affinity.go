// SPDX-License-Identifier: AGPL-3.0-only

package balancer

import (
	"container/list"
	"time"
)

// affinityCache remembers which backend last served a conversation key. It is
// a bounded LRU with a TTL; callers hold the balancer lock.
type affinityCache struct {
	ttl time.Duration
	max int
	ll  *list.List
	m   map[string]*list.Element
}

type affinityEntry struct {
	key     string
	backend string
	expires time.Time
}

func newAffinityCache(ttl time.Duration, maxEntries int) *affinityCache {
	return &affinityCache{ttl: ttl, max: maxEntries, ll: list.New(), m: map[string]*list.Element{}}
}

func (c *affinityCache) get(key string, now time.Time) string {
	if key == "" {
		return ""
	}
	e, ok := c.m[key]
	if !ok {
		return ""
	}
	ent := e.Value.(*affinityEntry)
	if now.After(ent.expires) {
		c.ll.Remove(e)
		delete(c.m, key)
		return ""
	}
	return ent.backend
}

func (c *affinityCache) put(key, backend string, now time.Time) {
	if key == "" || c.max <= 0 {
		return
	}
	if e, ok := c.m[key]; ok {
		ent := e.Value.(*affinityEntry)
		ent.backend, ent.expires = backend, now.Add(c.ttl)
		c.ll.MoveToFront(e)
		return
	}
	c.m[key] = c.ll.PushFront(&affinityEntry{key: key, backend: backend, expires: now.Add(c.ttl)})
	for c.ll.Len() > c.max {
		old := c.ll.Back()
		c.ll.Remove(old)
		delete(c.m, old.Value.(*affinityEntry).key)
	}
}

func (c *affinityCache) len() int { return c.ll.Len() }
