class PeekingIterator implements Iterator<Integer> {
    private final Iterator<Integer> it;
    private Integer pending;
    public PeekingIterator(Iterator<Integer> iterator) {
        it = iterator;
    }
    public Integer peek() {
        if (pending == null) pending = it.next();
        return pending;
    }
    public Integer next() {
        if (pending == null) return it.next();
        Integer x = pending;
        pending = null;
        return x;
    }
    public boolean hasNext() {
        return pending != null || it.hasNext();
    }
}
