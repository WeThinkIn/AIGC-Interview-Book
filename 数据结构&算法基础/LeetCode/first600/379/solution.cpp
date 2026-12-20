class PhoneDirectory {
    vector<int> free;
    vector<char> used;

public:
    PhoneDirectory(int maxNumbers) : used(maxNumbers) {
        while (maxNumbers > 0)
            free.push_back(--maxNumbers);
    }
    int get() {
        if (free.empty()) return -1;
        int x = free.back();
        free.pop_back();
        used[x] = 1;
        return x;
    }
    bool check(int number) {
        return !used[number];
    }
    void release(int number) {
        if (used[number]) {
            used[number] = 0;
            free.push_back(number);
        }
    }
};
