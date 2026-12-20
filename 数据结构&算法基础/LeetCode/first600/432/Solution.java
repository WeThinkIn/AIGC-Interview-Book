class AllOne {
    private static class Bucket {
        Bucket prev, next;
        int count;
        Set<String> keys = new LinkedHashSet<>();
        Bucket(int n) {
            count = n;
        }
    }
    private final Map<String, Bucket> at = new HashMap<>();
    private final Bucket head = new Bucket(0), tail = new Bucket(Integer.MAX_VALUE);
    public AllOne() {
        head.next = tail;
        tail.prev = head;
    }
    private Bucket after(Bucket p, int count) {
        if (p.next.count == count) return p.next;
        Bucket d = new Bucket(count);
        d.next = p.next;
        p.next.prev = d;
        d.prev = p;
        p.next = d;
        return d;
    }
    private void detach(Bucket p, String key) {
        p.keys.remove(key);
        if (p.keys.isEmpty()) {
            p.prev.next = p.next;
            p.next.prev = p.prev;
        }
    }
    public void inc(String key) {
        Bucket p = at.getOrDefault(key, head), q = after(p, p.count + 1);
        q.keys.add(key);
        at.put(key, q);
        if (p != head) detach(p, key);
    }
    public void dec(String key) {
        Bucket p = at.get(key);
        if (p.count == 1)
            at.remove(key);
        else {
            Bucket q = p.prev.count == p.count - 1 ? p.prev : after(p.prev, p.count - 1);
            q.keys.add(key);
            at.put(key, q);
        }
        detach(p, key);
    }
    public String getMaxKey() {
        return tail.prev == head ? "" : tail.prev.keys.iterator().next();
    }
    public String getMinKey() {
        return head.next == tail ? "" : head.next.keys.iterator().next();
    }
}
