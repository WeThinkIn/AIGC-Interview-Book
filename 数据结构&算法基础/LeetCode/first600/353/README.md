# 353. 贪吃蛇

中等 · 算法 · [原题](https://leetcode.cn/problems/design-snake-game/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../352/README.md) · [下一题](../354/README.md)

按移动指令更新蛇的格子和得分，移出边界或碰到自身时报告结束。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0353.Design%20Snake%20Game/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 用双端队列与集合维护身体及占用格

队首先存尾，队尾存头，集合记录占用。先计算新头位置，判断是否吃到当前食物，再按本步能否移走尾巴判断碰撞。

### 为什么成立

正常移动时当前尾格会同步腾空，其他身体格仍被占用。进食时尾巴不动，所有现有身体格都必须避开。两种情况分别检查即可。

时间复杂度为 `每步期望 O(1)`，辅助空间为 `O(L)，L 为蛇长，不计输入食物表`。

### 边界条件

同一时刻只有食物表中的下一项生效。坐标顺序是行和列，横向范围由宽度决定。

### Python 3

```python
from collections import deque


class SnakeGame:
    def __init__(self, width, height, food):
        self.w, self.h = width, height
        self.food = food
        self.parts = deque([(0, 0)])
        self.taken = {(0, 0)}
        self.score = 0
        self.dead = False

    def move(self, direction):
        if self.dead:
            return -1
        dx, dy = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}[direction]
        x, y = self.parts[-1]
        x += dx
        y += dy
        head = x, y
        grow = self.score < len(self.food) and [x, y] == self.food[self.score]
        if not (0 <= x < self.h and 0 <= y < self.w) or (
            head in self.taken and (grow or head != self.parts[0])
        ):
            self.dead = True
            return -1
        if grow:
            self.score += 1
        else:
            self.taken.remove(self.parts.popleft())
        self.parts.append(head)
        self.taken.add(head)
        return self.score
```

## C++ 与 Java 的实现细节

用双端队列按顺序保存蛇身，哈希集合检查占用。没有吃到食物时尾巴会离开，因此本次允许移动到旧尾的位置。越界或撞到身体后固定返回负一。每步期望 O(1)，存储与蛇身长度及食物数量成正比。

### C++

```cpp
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
```

### Java

```java
class SnakeGame {
    private final int w, h;
    private final int[][] food;
    private int score;
    private boolean dead;
    private final Deque<Integer> body = new ArrayDeque<>();
    private final Set<Integer> seen = new HashSet<>();
    public SnakeGame(int width, int height, int[][] food) {
        w = width;
        h = height;
        this.food = food;
        body.add(0);
        seen.add(0);
    }
    public int move(String direction) {
        if (dead) return -1;
        int r = body.getLast() / w, c = body.getLast() % w;
        switch (direction.charAt(0)) {
            case 'U':
                r--;
                break;
            case 'D':
                r++;
                break;
            case 'L':
                c--;
                break;
            default:
                c++;
        }
        int id = r * w + c;
        boolean grow = score < food.length && food[score][0] == r && food[score][1] == c;
        if (r < 0 || r >= h || c < 0 || c >= w
            || (seen.contains(id) && (grow || id != body.getFirst()))) {
            dead = true;
            return -1;
        }
        if (grow)
            score++;
        else
            seen.remove(body.removeFirst());
        seen.add(id);
        body.addLast(id);
        return score;
    }
}
```

## 本地复核

Python 3 通过 2 项断言、C++ 通过 0 + 3 组、Java 通过 0 + 3 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
