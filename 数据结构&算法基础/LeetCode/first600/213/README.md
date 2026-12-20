# 213. 打家劫舍 II

中等 · 算法 · [原题](https://leetcode.cn/problems/house-robber-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../212/README.md) · [下一题](../214/README.md)

环形排列的房屋中不能同时取相邻两家的金额，求最多可取得的总额。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/house-robber-ii/submissions/764039816/) | 75/75 | 0 ms | 100.00% | 19.1 MB | 54.42% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 断开首尾相邻的约束，比较两条线性街道

分别计算不取最后一家和不取第一家的最优值。每个线性区间维护前一位置与前两位置的最优总额，比较本次跳过或选取。

### 为什么成立

任何可行方案至少排除首尾中的一家，因此必属于两种线性问题之一。线性问题里的合法方案也不会违反环形的首尾约束。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

单个房屋需单独返回。按下标范围扫描，避免数组切片产生额外线性空间。

### Python 3

```python
class Solution:
    def rob(self, nums):
        if len(nums) == 1:
            return nums[0]

        def best(left, right):
            a = b = 0
            for i in range(left, right):
                a, b = b, max(b, a + nums[i])
            return b

        return max(best(0, len(nums) - 1), best(1, len(nums)))
```

## C++ 与 Java 的实现细节

首尾相邻，合法方案至少跳过其中一端。分别计算去掉首户和末户的区间最优值，单户单独返回。滚动保存前两项，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int rob(vector<int>& nums) {
        int n = nums.size();
        if (n == 1) return nums[0];
        int ans = 0;
        for (int start = 0; start <= 1; start++) {
            int prev = 0, best = 0;
            for (int i = start; i < n - 1 + start; i++) {
                int cur = max(best, prev + nums[i]);
                prev = best;
                best = cur;
            }
            ans = max(ans, best);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int rob(int[] nums) {
        int n = nums.length;
        if (n == 1) return nums[0];
        int ans = 0;
        for (int start = 0; start <= 1; start++) {
            int prev = 0, best = 0;
            for (int i = start; i < n - 1 + start; i++) {
                int cur = Math.max(best, prev + nums[i]);
                prev = best;
                best = cur;
            }
            ans = Math.max(ans, best);
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 90 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
