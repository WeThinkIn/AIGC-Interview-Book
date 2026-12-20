class Solution {
    public int[] topKFrequent(int[] nums, int k) {
        Map<Integer, Integer> freq = new HashMap<>();
        for (int x : nums) freq.merge(x, 1, Integer::sum);
        int[] head = new int[nums.length + 1], next = new int[freq.size() + 1],
              values = new int[freq.size() + 1];
        int index = 0;
        for (var e : freq.entrySet()) {
            int count = e.getValue();
            values[++index] = e.getKey();
            next[index] = head[count];
            head[count] = index;
        }
        int[] out = new int[k];
        int size = 0;
        for (int c = nums.length; c > 0 && size < k; c--)
            for (int j = head[c]; j != 0 && size < k; j = next[j]) out[size++] = values[j];
        return out;
    }
}
