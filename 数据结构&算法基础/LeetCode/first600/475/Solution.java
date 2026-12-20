class Solution {
    public int findRadius(int[] houses, int[] heaters) {
        Arrays.sort(houses);
        Arrays.sort(heaters);
        int j = 0, ans = 0;
        for (int x : houses) {
            while (
                j + 1 < heaters.length && Math.abs(x - heaters[j + 1]) <= Math.abs(x - heaters[j]))
                j++;
            ans = Math.max(ans, Math.abs(x - heaters[j]));
        }
        return ans;
    }
}
