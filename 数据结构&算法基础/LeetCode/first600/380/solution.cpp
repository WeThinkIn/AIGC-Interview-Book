class RandomizedSet {
    vector<int> values;
    unordered_map<int, int> ids;
    mt19937 rng{random_device{}()};

public:
    bool insert(int val) {
        if (!ids.emplace(val, values.size()).second) return false;
        values.push_back(val);
        return true;
    }
    bool remove(int val) {
        auto p = ids.find(val);
        if (p == ids.end()) return false;
        int i = p->second;
        values[i] = values.back();
        ids[values[i]] = i;
        values.pop_back();
        ids.erase(p);
        return true;
    }
    int getRandom() {
        return values[uniform_int_distribution<int>(0, values.size() - 1)(rng)];
    }
};
