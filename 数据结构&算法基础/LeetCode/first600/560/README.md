# 560. 和为 K 的子数组

中等 · 算法 · [原题](https://leetcode.cn/problems/subarray-sum-equals-k/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../559/README.md) · [下一题](../561/README.md)

求连续子数组中，元素和恰好等于 k 的非空区间数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/subarray-sum-equals-k/submissions/764027253/) | 93/93 | 27 ms | 97.00% | 21.6 MB | 72.42% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按出现次数记录前缀和

设当前前缀和为 S。若某个更早的前缀和等于 S−k，中间这段和就等于 k。因此先累加此前 S−k 的出现次数，再登记 S。

### 为什么成立

每个区间由唯一的一对前缀位置确定，在扫描到右端时恰好计数一次。初始前缀和 0 出现一次，对应从数组开头起算的区间。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

当 k 为 0 时，先登记再查表会多算空区间。含负数时，向右扩展也可能减小区间和。

### Python 3

```python
class Solution:
    def subarraySum(self, nums: list[int], k: int) -> int:
        count = {0: 1}
        prefix = answer = 0
        for value in nums:
            prefix += value
            answer += count.get(prefix - k, 0)
            count[prefix] = count.get(prefix, 0) + 1
        return answer
```

## C++ 与 Java 的实现细节

记录每种前缀和在当前位置之前出现的次数，先查询当前和减 k，再加入当前和，避免把空区间计入。期望时间 O(n)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int subarraySum(vector<int>& nums, int k) {
        unordered_map<int, int> count;
        count.reserve(nums.size() + 1);
        count[0] = 1;
        int s = 0, ans = 0;
        for (int x : nums) {
            s += x;
            auto pos = count.find(s - k);
            if (pos != count.end()) ans += pos->second;
            ++count[s];
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int subarraySum(int[] nums, int k) {
        Map<Integer, Integer> count = new HashMap<>();
        count.put(0, 1);
        int sum = 0, ans = 0;
        for (int x : nums) {
            sum += x;
            ans += count.getOrDefault(sum - k, 0);
            count.merge(sum, 1, Integer::sum);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
