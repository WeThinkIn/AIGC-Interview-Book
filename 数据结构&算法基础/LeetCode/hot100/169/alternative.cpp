class Solution {
public:
    int majorityElement(vector<int>& nums) {
        int vote = 0, choice = 0;
        int remaining = nums.size();
        for (int x : nums) {
            if (!vote) choice = x;
            vote += (x == choice ? 1 : -1);
            if (vote > --remaining) break;
        }
        return choice;
    }
};
