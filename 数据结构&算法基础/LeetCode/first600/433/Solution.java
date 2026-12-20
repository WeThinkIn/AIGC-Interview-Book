class Solution {
    public int minMutation(String startGene, String endGene, String[] bank) {
        if (startGene.equals(endGene)) return 0;
        Deque<String> q = new ArrayDeque<>();
        q.add(startGene);
        boolean[] seen = new boolean[bank.length];
        for (int d = 1; !q.isEmpty(); d++) {
            int count = q.size();
            while (count-- > 0) {
                String s = q.remove();
                for (int i = 0; i < bank.length; i++) {
                    if (seen[i]) continue;
                    int diff = 0;
                    for (int j = 0; j < s.length() && diff <= 1; j++)
                        if (s.charAt(j) != bank[i].charAt(j)) diff++;
                    if (diff != 1) continue;
                    if (bank[i].equals(endGene)) return d;
                    seen[i] = true;
                    q.add(bank[i]);
                }
            }
        }
        return -1;
    }
}
