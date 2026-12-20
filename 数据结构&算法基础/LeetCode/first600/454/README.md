# 454. 四数相加 II

中等 · 算法 · [原题](https://leetcode.cn/problems/4sum-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../453/README.md) · [下一题](../455/README.md)

四个数组各选一个下标，统计元素总和为零的下标四元组数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/4sum-ii/submissions/764050286/) | 133/133 | 319 ms | 97.64% | 19.1 MB | 90.05% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按两两之和拆分四元组

先统计前两个数组每个和的出现次数，再枚举后两个数组的和，累加对应相反数的出现次数。

### 为什么成立

固定后两个下标，能补成零的前两个下标对必须给出唯一的目标和。频数表准确保留了所有下标选择的重数。

时间复杂度为 `期望 O(n²)`，辅助空间为 `O(n²)`。

### 边界条件

相同数值的不同下标要分别计数，因此不能只判断某个和是否存在。

### Python 3

```python
from collections import Counter


class Solution:
    def fourSumCount(self, nums1, nums2, nums3, nums4):
        pairs = Counter(a + b for a in nums1 for b in nums2)
        return sum(pairs[-c - d] for c in nums3 for d in nums4)
```

## C++ 与 Java 的实现细节

把前两组的每个数对之和与出现次数放进哈希表。后两组查询相反数，让相同值但下标不同的组合都被计入。期望时间 O(n²)，空间 O(n²)。

### C++

```cpp
class Solution {
public:
    int fourSumCount(vector<int>& nums1, vector<int>& nums2, vector<int>& nums3,
                     vector<int>& nums4) {
        unordered_map<int, int> count;
        count.reserve(nums1.size() * nums2.size());
        for (int a : nums1)
            for (int b : nums2)
                count[a + b]++;
        int ans = 0;
        for (int c : nums3)
            for (int d : nums4) {
                auto it = count.find(-c - d);
                if (it != count.end()) ans += it->second;
            }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int fourSumCount(int[] nums1, int[] nums2, int[] nums3, int[] nums4) {
        Map<Integer, Integer> count = new HashMap<>();
        for (int a : nums1)
            for (int b : nums2)
                count.merge(a + b, 1, Integer::sum);
        int ans = 0;
        for (int c : nums3)
            for (int d : nums4)
                ans += count.getOrDefault(-c - d, 0);
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
