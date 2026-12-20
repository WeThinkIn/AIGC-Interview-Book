class Solution {
    public List<Integer> killProcess(List<Integer> pid, List<Integer> ppid, int kill) {
        Map<Integer, List<Integer>> children = new HashMap<>();
        for (int i = 0; i < pid.size(); i++)
            children.computeIfAbsent(ppid.get(i), v -> new ArrayList<>()).add(pid.get(i));
        List<Integer> out = new ArrayList<>();
        out.add(kill);
        for (int i = 0; i < out.size(); i++) {
            var kids = children.get(out.get(i));
            if (kids != null) out.addAll(kids);
        }
        return out;
    }
}
