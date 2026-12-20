# 198. 打家劫舍

中等 · 算法 · [原题](https://leetcode.cn/problems/house-robber/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../197/README.md) · [下一题](../199/README.md)

从一排房屋中选取若干互不相邻的位置，使金额总和最大。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/house-robber/submissions/764030441/) | 70/70 | 0 ms | 100.00% | 19 MB | 87.11% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 跳过当前房屋或隔一间接上收益

维护处理到前一间、前两间房屋时各自能获得的最高金额。遇到当前金额 x，比较不取当前房屋的旧答案和取当前房屋时的隔位答案加 x。

### 为什么成立

任意可行方案必然属于取当前房屋或不取这两类。取时前一间被排除，前面的部分可以独立最优。不取时直接沿用前一段最优值。两者取大即可。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

不能简单比较所有奇数位与偶数位的和。例如 [2,1,1,2] 同时选两端得到 4，高于两组奇偶位和。

### Python 3

```python
class Solution:
    def rob(self, nums):
        older = prev = 0
        for value in nums:
            older, prev = prev, max(prev, older + value)
        return prev
```

## C++ 与 Java 的实现细节

处理第 i 个房屋时，只比较跳过它的历史最优和取它后加上前两间之前的最优。只保留两个历史量，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int rob(vector<int>& nums) {
        int prev = 0, best = 0;
        for (int x : nums) {
            int next = max(best, prev + x);
            prev = best;
            best = next;
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int rob(int[] nums) {
        int prev = 0, best = 0;
        for (int x : nums) {
            int next = Math.max(best, prev + x);
            prev = best;
            best = next;
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
