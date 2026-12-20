# 152. 乘积最大子数组

中等 · 算法 · [原题](https://leetcode.cn/problems/maximum-product-subarray/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../151/README.md) · [下一题](../153/README.md)

寻找乘积最大的非空连续子数组，输入可以含有负数和零。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764030733/) | 192/192 | 3 ms | 97.02% | 19.4 MB | 98.90% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764172699/) | 192/192 | 0 ms | 100.00% | 17.5 MB | 71.22% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-product-subarray/submissions/764172742/) | 192/192 | 2 ms | 92.37% | 46.6 MB | 27.14% |

</div>

## 同时保留最大与最小的结尾乘积

每一步分别保存以上一位置结尾的最大、最小乘积。当前值为负时，先交换二者，因为乘以负数会翻转大小关系。然后在延长旧段与仅取当前值之间更新。

### 为什么成立

所有以当前位置结束的乘积都来自前一位置的某个乘积乘以当前数，或当前数本身。乘法单调或反向单调，所以只需要两个极值。对每个位置的局部最大值再取全局最大。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 个整数`。

### 边界条件

只维护最大值会漏掉两个负数相乘的情况，例如 [−2,3,−4]。遇到零时递推自然允许下一步重新开始。

### Python 3

```python
class Solution:
    def maxProduct(self, nums):
        high = low = 1
        best = nums[0]
        for x in nums:
            if x < 0:
                high, low = low, high
            high = max(x, x * high)
            low = min(x, x * low)
            if high > best:
                best = high
        return best
```

## C++ 与 Java 的实现细节

遇到负数时最小乘积可能变成新的最大乘积，所以同时保存两端极值，并与当前值单独成段比较。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int maxProduct(vector<int>& nums) {
        int low = 1, high = 1, best = INT_MIN;
        for (int x : nums) {
            int u = low * x, v = high * x;
            low = min(x, min(u, v));
            high = max(x, max(u, v));
            best = max(best, high);
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int maxProduct(int[] nums) {
        int low = 1, high = 1, best = Integer.MIN_VALUE;
        for (int x : nums) {
            int u = low * x, v = high * x;
            low = Math.min(x, Math.min(u, v));
            high = Math.max(x, Math.max(u, v));
            best = Math.max(best, high);
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 10 组、Java 通过 2 + 10 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
