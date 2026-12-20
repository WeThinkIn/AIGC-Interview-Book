class Twitter {
    private final Map<Integer, Deque<int[]>> posts = new HashMap<>();
    private final Map<Integer, Set<Integer>> follows = new HashMap<>();
    private int tick;
    public void postTweet(int userId, int tweetId) {
        var q = posts.computeIfAbsent(userId, x -> new ArrayDeque<>());
        q.addFirst(new int[] {++tick, tweetId});
        if (q.size() > 10) q.removeLast();
    }
    private void take(int u, PriorityQueue<int[]> top) {
        var q = posts.get(u);
        if (q == null) return;
        for (var x : q) {
            if (top.size() == 10) {
                if (x[0] < top.peek()[0]) break;
                top.remove();
            }
            top.add(x);
        }
    }
    public List<Integer> getNewsFeed(int userId) {
        var top = new PriorityQueue<int[]>((a, b) -> Integer.compare(a[0], b[0]));
        take(userId, top);
        for (int u : follows.getOrDefault(userId, Collections.emptySet()))
            take(u, top);
        List<Integer> ans = new ArrayList<>();
        while (!top.isEmpty())
            ans.add(top.remove()[1]);
        Collections.reverse(ans);
        return ans;
    }
    public void follow(int a, int b) {
        if (a != b) follows.computeIfAbsent(a, x -> new HashSet<>()).add(b);
    }
    public void unfollow(int a, int b) {
        if (follows.containsKey(a)) follows.get(a).remove(b);
    }
}
