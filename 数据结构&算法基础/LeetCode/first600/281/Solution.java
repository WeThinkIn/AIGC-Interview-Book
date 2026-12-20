public class ZigzagIterator {
    private final Queue<Iterator<Integer>> q = new ArrayDeque<>();
    public ZigzagIterator(List<Integer> v1, List<Integer> v2) {
        if (!v1.isEmpty()) q.add(v1.iterator());
        if (!v2.isEmpty()) q.add(v2.iterator());
    }
    public int next() {
        var it = q.remove();
        int x = it.next();
        if (it.hasNext()) q.add(it);
        return x;
    }
    public boolean hasNext() {
        return !q.isEmpty();
    }
}
