class Solution {
    public String[] findRestaurant(String[] list1, String[] list2) {
        Map<String, Integer> pos = new HashMap<>();
        for (int i = 0; i < list1.length; i++)
            pos.put(list1[i], i);
        int best = Integer.MAX_VALUE;
        List<String> out = new ArrayList<>();
        for (int i = 0; i < list2.length && i <= best; i++) {
            Integer j = pos.get(list2[i]);
            if (j == null) continue;
            int sum = i + j;
            if (sum < best) {
                best = sum;
                out.clear();
            }
            if (sum == best) out.add(list2[i]);
        }
        return out.toArray(new String[0]);
    }
}
