class SnakeGame {
    int w, h, score = 0;
    bool dead = false;
    vector<vector<int>> food;
    deque<int> body{0};
    unordered_set<int> seen{0};

public:
    SnakeGame(int width, int height, vector<vector<int>>& food) : w(width), h(height), food(food) {}
    int move(string direction) {
        if (dead) return -1;
        char d = direction[0];
        int r = body.back() / w + (d == 'D') - (d == 'U'),
            c = body.back() % w + (d == 'R') - (d == 'L');
        int id = r * w + c;
        bool grow = score < food.size() && food[score][0] == r && food[score][1] == c;
        if (r < 0 || r >= h || c < 0 || c >= w ||
            (seen.count(id) && (grow || id != body.front()))) {
            dead = true;
            return -1;
        }
        if (grow)
            score++;
        else {
            seen.erase(body.front());
            body.pop_front();
        }
        seen.insert(id);
        body.push_back(id);
        return score;
    }
};
