class Solution {
public:
    int poorPigs(int buckets, int minutesToDie, int minutesToTest) {
        int states = minutesToTest / minutesToDie + 1, capacity = 1, pigs = 0;
        while (capacity < buckets) {
            capacity *= states;
            pigs++;
        }
        return pigs;
    }
};
