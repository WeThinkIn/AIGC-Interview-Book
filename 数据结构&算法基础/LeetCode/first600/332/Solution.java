class Solution {
    public List<String> findItinerary(List<List<String>> tickets) {
        Map<String, ArrayList<String>> edges = new HashMap<>();
        for (List<String> t : tickets)
            edges.computeIfAbsent(t.get(0), u -> new ArrayList<>()).add(t.get(1));
        for (var v : edges.values())
            v.sort(Collections.reverseOrder());
        Deque<String> st = new ArrayDeque<>();
        List<String> ans = new ArrayList<>();
        st.push("JFK");
        while (!st.isEmpty()) {
            var next = edges.get(st.peek());
            if (next == null || next.isEmpty())
                ans.add(st.pop());
            else
                st.push(next.remove(next.size() - 1));
        }
        Collections.reverse(ans);
        return ans;
    }
}
