# 525. 连续数组

中等 · 算法 · [原题](https://leetcode.cn/problems/contiguous-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../524/README.md) · [下一题](../526/README.md)

求二进制数组中零与一数量相等的最长连续段。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/contiguous-array/submissions/764053772/) | 566/566 | 60 ms | 99.65% | 25 MB | 59.08% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 记录每种零一差值的最早位置

遇到一加一，遇到零减一。把每个前缀差值第一次出现时的下标保留下来，再次出现时用下标差更新长度。

### 为什么成立

两个前缀差值相同，说明中间这一段净增量为零。对同一右端点，取最早出现位置可得到最长长度。

时间复杂度为 `期望 O(n)`，辅助空间为 `O(n)`。

### 边界条件

把空前缀记作下标负一，避免漏掉从数组开头起的答案。

### Python 3

```python
class Solution:
    def findMaxLength(self, nums):
        first = {0: -1}
        total = best = 0
        for i, x in enumerate(nums):
            total += 1 if x else -1
            start = first.setdefault(total, i)
            if i - start > best:
                best = i - start
        return best
```

## C++ 与 Java 的实现细节

把 0 记成负一，等量的零和一对应和为零的区间。前缀和加 n 后落在 0 到 2n，用数组记录首次出现位置，重复出现时更新最长距离。时间与空间均为 O(n)。

### C++

```cpp
class Solution {
public:
    int findMaxLength(vector<int>& nums) {
        int n = nums.size(), sum = n, ans = 0;
        vector<int> first(2 * n + 1, -2);
        first[n] = -1;
        for (int i = 0; i < n; i++) {
            sum += nums[i] == 0 ? -1 : 1;
            if (first[sum] == -2)
                first[sum] = i;
            else
                ans = max(ans, i - first[sum]);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int findMaxLength(int[] nums) {
        int n = nums.length, sum = n, ans = 0;
        int[] first = new int[2 * n + 1];
        Arrays.fill(first, -2);
        first[n] = -1;
        for (int i = 0; i < n; i++) {
            sum += nums[i] == 0 ? -1 : 1;
            if (first[sum] == -2)
                first[sum] = i;
            else
                ans = Math.max(ans, i - first[sum]);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
