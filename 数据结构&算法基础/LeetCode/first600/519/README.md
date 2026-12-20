# 519. 随机翻转矩阵

中等 · 算法 · [原题](https://leetcode.cn/problems/random-flip-matrix/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../518/README.md) · [下一题](../520/README.md)

每次均匀选取一个尚为零的矩阵位置翻成一，并支持清空所有翻转记录。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/random-flip-matrix/submissions/764053448/) | 20/20 | 4 ms | 64.29% | 19.4 MB | 92.86% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/random-flip-matrix/submissions/764161086/) | 20/20 | 3 ms | 85.71% | 19.5 MB | 76.19% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只记录已变动位置的局部洗牌

把格子视为线性数组。随机选取剩余区间的一个位置并移出，将区间末项填入空位。没有动过的位置保持原编号，只在字典中保存发生交换的部分。

### 为什么成立

每一步剩余区间都与未翻转格子一一对应。抽出一个位置并缩短区间，不改变其余格子下次被选中的相对概率。k 为本轮翻转次数。

时间复杂度为 `翻转期望 O(1)，重置释放 O(k) 项`，辅助空间为 `O(k)`。

### 边界条件

若抽到的就是最后一项，无需回填。重置只需清掉映射并恢复长度，矩阵再大也不用逐格初始化。

### Python 3 · 基础解

```python
from random import randrange


class Solution:
    def __init__(self, m, n):
        self.cols = n
        self.size = m * n
        self.reset()

    def flip(self):
        i = randrange(self.left)
        self.left -= 1
        value = self.moved.get(i, i)
        last = self.moved.pop(self.left, self.left)
        if i != self.left:
            self.moved[i] = last
        return list(divmod(value, self.cols))

    def reset(self):
        self.moved = {}
        self.left = self.size
```

## 只覆盖被抽位置的映射，保留失效尾部

将未选中的格子编号视为一个连续活动区间。随机抽一个位置，用最后一个位置对应的格子覆盖它，随后只缩短活动区间。

区间内每个位置都对应唯一的未访问格。每次抽样等概率，覆盖后仍然一一对应。缩短区间以外的旧映射永远不会再被读取。

时间为 每次翻转期望 O(1)，重置释放 O(f) 个映射，辅助空间为 O(f)，f 为本轮翻转次数。抽中尾项时也可直接覆盖，重置时清空整张映射。

### Python 3 · 对照解

```python
from random import randrange


class Solution:
    def __init__(self, m, n):
        self.size = m * n
        self.n = n
        self.reset()

    def flip(self):
        j = randrange(self.remaining)
        self.remaining -= 1
        value = self.swap.get(j, j)
        self.swap[j] = self.swap.get(self.remaining, self.remaining)
        return [value // self.n, value % self.n]

    def reset(self):
        self.remaining = self.size
        self.swap = {}
```

## C++ 与 Java 的实现细节

把尚未翻转的格子看成一段连续编号，每次均匀抽取一个位置，再用末尾位置替补。映射只记录与初始位置不同的项。单次翻转期望 O(1)，做过 f 次翻转后重置和空间上界 O(f)。

### C++

```cpp
class Solution {
    int m, n, left;
    unordered_map<int, int> moved;
    mt19937 rng{random_device{}()};
    int value(int i) {
        auto p = moved.find(i);
        return p == moved.end() ? i : p->second;
    }

public:
    Solution(int m, int n) : m(m), n(n), left(m * n) {}
    vector<int> flip() {
        int i = uniform_int_distribution<int>(0, left - 1)(rng);
        int v = value(i);
        --left;
        if (i != left) moved[i] = value(left);
        moved.erase(left);
        return {v / n, v % n};
    }
    void reset() {
        moved.clear();
        left = m * n;
    }
};
```

### Java

```java
class Solution {
    private final int m, n;
    private int left;
    private final Map<Integer, Integer> moved = new HashMap<>();
    public Solution(int m, int n) {
        this.m = m;
        this.n = n;
        left = m * n;
    }
    public int[] flip() {
        int i = java.util.concurrent.ThreadLocalRandom.current().nextInt(left);
        int v = moved.getOrDefault(i, i);
        --left;
        if (i != left) moved.put(i, moved.getOrDefault(left, left));
        moved.remove(left);
        return new int[] {v / n, v % n};
    }
    public void reset() {
        moved.clear();
        left = m * n;
    }
}
```

## 本地复核

基础解 通过 1 + 46 组、对照解 通过 1 + 46 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
