public class NestedIterator implements Iterator<Integer> {
    private final Deque<Iterator<NestedInteger>> levels = new ArrayDeque<>();
    private Integer pending;
    public NestedIterator(List<NestedInteger> nestedList) {
        levels.push(nestedList.iterator());
    }
    public boolean hasNext() {
        if (pending != null) return true;
        while (!levels.isEmpty()) {
            var it = levels.peek();
            if (!it.hasNext()) {
                levels.pop();
                continue;
            }
            var x = it.next();
            if (x.isInteger()) {
                pending = x.getInteger();
                return true;
            }
            levels.push(x.getList().iterator());
        }
        return false;
    }
    public Integer next() {
        if (!hasNext()) throw new NoSuchElementException();
        int x = pending;
        pending = null;
        return x;
    }
}
