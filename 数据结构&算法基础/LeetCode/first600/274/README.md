# 274. H 指数

中等 · 算法 · [原题](https://leetcode.cn/problems/h-index/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../273/README.md) · [下一题](../275/README.md)

给定各篇论文的引用数，求至少有 h 篇论文各被引用不少于 h 次的最大 h。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/h-index/submissions/764043510/) | 83/83 | 0 ms | 100.00% | 19.2 MB | 39.84% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按引用数分桶并累计后缀频数

引用次数超过论文总数时统一放到最后一桶。从大到小扫描桶，累加引用数不低于当前候选值的论文数。

### 为什么成立

h 不会超过论文总数，所以将更高引用数合并不会改变任意候选值的判定。降序搜索第一次满足条件的值正是最大可行值。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

若没有论文被引用，所有正候选都不满足，返回零。

### Python 3

```python
class Solution:
    def hIndex(self, citations):
        n = len(citations)
        counts = [0] * (n + 1)
        for c in citations:
            counts[min(c, n)] += 1
        papers = 0
        for h in range(n, 0, -1):
            papers += counts[h]
            if papers >= h:
                return h
        return 0
```

## C++ 与 Java 的实现细节

h 指数至多等于论文数，所有更大的引用数合并到最后一个桶。从高到低累加，第一次论文数达到阈值时，阈值即为答案。时间与空间均为 O(n)。

### C++

```cpp
class Solution {
public:
    int hIndex(vector<int>& citations) {
        int n = citations.size();
        vector<int> count(n + 1);
        for (int x : citations)
            count[min(x, n)]++;
        int total = 0;
        for (int h = n; h > 0; h--) {
            total += count[h];
            if (total >= h) return h;
        }
        return 0;
    }
};
```

### Java

```java
class Solution {
    public int hIndex(int[] citations) {
        int n = citations.length;
        int[] count = new int[n + 1];
        for (int x : citations)
            count[Math.min(x, n)]++;
        int total = 0;
        for (int h = n; h > 0; h--) {
            total += count[h];
            if (total >= h) return h;
        }
        return 0;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
