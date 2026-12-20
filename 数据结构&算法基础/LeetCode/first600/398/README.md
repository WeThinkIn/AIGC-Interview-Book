# 398. 随机数索引

中等 · 算法 · [原题](https://leetcode.cn/problems/random-pick-index/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../397/README.md) · [下一题](../399/README.md)

给定一个可能有重复元素的数组，每次等概率返回指定值的某个下标。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/random-pick-index/submissions/764047631/) | 17/17 | 46 ms | 38.91% | 29.2 MB | 38.13% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/random-pick-index/submissions/764146739/) | 17/17 | 35 ms | 89.84% | 25.2 MB | 96.88% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 为每个目标值预先收集出现位置

按值建立倒排表，遍历时把当前位置追加到对应数组。查询只需在目标值所属的下标数组中均匀选一个。

### 为什么成立

每个满足条件的位置出现一次，其余位置都未进入目标数组。若目标值出现 k 次，每个合法下标的概率就是 1/k。

时间复杂度为 `预处理期望 O(n)，抽样期望 O(1)`，辅助空间为 `O(n)`。

### 边界条件

题目保证目标存在。空间不足时可在每次查询时遍历数组，只对命中的位置做蓄水池抽样。

### Python 3 · 基础解

```python
from random import choice


class Solution:
    def __init__(self, nums):
        self.positions = {}
        for i, v in enumerate(nums):
            self.positions.setdefault(v, []).append(i)

    def pick(self, target):
        return choice(self.positions[target])
```

## 仅在重复时分配下标列表

首次出现只记录整数下标，第二次出现再转成列表。查询时单个下标直接返回，多项才执行均匀抽样。

逐项追加后每个值记录的下标互不重复且没有遗漏。单项的唯一合法概率是 1，多项时每个下标有同等机会。

时间为 预处理期望 O(n)，查询期望 O(1)，辅助空间为 O(n)。零下标合法，需要和查不到的 None 区分。该写法在大量不同值只出现一次时能减少列表开销。

### Python 3 · 对照解

```python
from random import choice


class Solution:
    def __init__(self, nums):
        self.index = {}
        for i, x in enumerate(nums):
            group = self.index.get(x)
            if group is None:
                self.index[x] = i
            elif type(group) is int:
                self.index[x] = [group, i]
            else:
                group.append(i)

    def pick(self, target):
        group = self.index[target]
        return group if type(group) is int else choice(group)
```

## C++ 与 Java 的实现细节

将每个值的所有出现下标放入同一组，每次从目标组中均匀抽一个下标。构建期望时间 O(n)，之后单次期望时间 O(1)，辅助空间 O(n)。适合多次查询。

### C++

```cpp
class Solution {
    unordered_map<int, vector<int>> pos;
    mt19937 rng{random_device{}()};

public:
    Solution(vector<int>& nums) {
        for (int i = 0; i < nums.size(); i++)
            pos[nums[i]].push_back(i);
    }
    int pick(int target) {
        const auto& v = pos.at(target);
        return v[uniform_int_distribution<int>(0, v.size() - 1)(rng)];
    }
};
```

### Java

```java
class Solution {
    private final Map<Integer, List<Integer>> pos = new HashMap<>();
    public Solution(int[] nums) {
        for (int i = 0; i < nums.length; i++)
            pos.computeIfAbsent(nums[i], k -> new ArrayList<>()).add(i);
    }
    public int pick(int target) {
        var v = pos.get(target);
        return v.get(java.util.concurrent.ThreadLocalRandom.current().nextInt(v.size()));
    }
}
```

## 本地复核

基础解 通过 1 + 46 组、对照解 通过 1 + 46 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
