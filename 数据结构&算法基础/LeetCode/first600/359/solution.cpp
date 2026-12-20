class Logger {
    unordered_map<string, int> last;

public:
    bool shouldPrintMessage(int timestamp, string message) {
        auto p = last.find(message);
        if (p != last.end() && timestamp - p->second < 10) return false;
        last[message] = timestamp;
        return true;
    }
};
