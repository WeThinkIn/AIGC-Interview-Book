# 128. 最长连续序列

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-consecutive-sequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../127/README.md) · [下一题](../129/README.md)

求无序整数数组中最长连续整数段的长度，输入顺序不影响答案。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764026882/) | 85/85 | 46 ms | 77.49% | 35.9 MB | 53.99% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764171966/) | 85/85 | 99 ms | 56.80% | 86.9 MB | 73.73% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/longest-consecutive-sequence/submissions/764172010/) | 85/85 | 30 ms | 61.60% | 93.9 MB | 19.91% |

</div>

## 只从没有前驱的数字开始扩展

先去重。只有当 x−1 不在集合中，才从 x 开始依次探测 x+1、x+2。用第一个缺失值减去起点得到长度。

### 为什么成立

每个连续段恰有一个最小值。从这个值出发可以覆盖整段，其余元素只检查一次前驱，所以所有内层探测的总次数与不同数字的个数同阶。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

枚举起点时也必须遍历去重后的集合。大量重复起点会让同一段被反复扫描。

### Python 3

```python
class Solution:
    def longestConsecutive(self, nums: list[int]) -> int:
        values = set(nums)
        best = 0
        for start in values:
            if start - 1 in values:
                continue
            end = start + 1
            while end in values:
                end += 1
            if end - start > best:
                best = end - start
        return best
```

## C++ 与 Java 的实现细节

遍历去重集合，只从不存在前驱的数开始向右扩展。这样每条连续段只被扫描一次，期望 O(n) 时间，O(n) 空间。

### C++

```cpp
class Solution {
public:
    int longestConsecutive(vector<int>& nums) {
        unordered_set<int> s(nums.begin(), nums.end());
        int best = 0;
        for (int x : s) {
            if (x != INT_MIN && s.count(x - 1)) continue;
            int y = x;
            while (y != INT_MAX && s.count(y + 1)) ++y;
            best = max(best, y - x + 1);
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int longestConsecutive(int[] nums) {
        Set<Integer> s = new HashSet<>();
        for (int v : nums) s.add(v);
        int best = 0;
        for (int x : s) {
            if (x != Integer.MIN_VALUE && s.contains(x - 1))
                continue;
            int y = x;
            while (y != Integer.MAX_VALUE && s.contains(y + 1)) y++;
            best = Math.max(best, y - x + 1);
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
