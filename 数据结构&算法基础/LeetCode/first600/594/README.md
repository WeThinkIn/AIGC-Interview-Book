# 594. 最长和谐子序列

简单 · 算法 · [原题](https://leetcode.cn/problems/longest-harmonious-subsequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../593/README.md) · [下一题](../595/README.md)

求最大值与最小值之差恰好为一的最长子序列。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-harmonious-subsequence/submissions/764149015/) | 208/208 | 19 ms | 92.48% | 20.8 MB | 10.28% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 把相邻整数的频次合并

先记每个整数的出现次数，枚举较小值 x，只在 x+1 也出现时把两项的次数相加。

### 为什么成立

差为一的整数集合只能包含一对相邻数，并且两者都要出现。按原数组顺序保留这两种数的所有位置，就能取得该对的最大长度。

时间复杂度为 `O(n) 期望`，辅助空间为 `O(d)，d 为不同整数个数`。

### 边界条件

只有一个不同数或各数都不相邻时，返回零。

### Python 3

```python
from collections import Counter


class Solution:
    def findLHS(self, nums):
        counts = Counter(nums)
        return max(
            (size + counts[x + 1] for x, size in counts.items() if x + 1 in counts),
            default=0,
        )
```

## C++ 与 Java 的实现细节

最大最小差必须恰好为一。按值计数后只看相邻值都存在的组合，取两组频次和的最大值。期望时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int findLHS(vector<int>& nums) {
        unordered_map<int, int> count;
        for (int x : nums)
            count[x]++;
        int best = 0;
        for (auto [x, c] : count) {
            auto p = count.find(x + 1);
            if (p != count.end()) best = max(best, c + p->second);
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int findLHS(int[] nums) {
        Map<Integer, Integer> count = new HashMap<>();
        for (int x : nums)
            count.merge(x, 1, Integer::sum);
        int best = 0;
        for (var e : count.entrySet()) {
            Integer v = count.get(e.getKey() + 1);
            if (v != null) best = Math.max(best, e.getValue() + v);
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
