# 376. 摆动序列

中等 · 算法 · [原题](https://leetcode.cn/problems/wiggle-subsequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../375/README.md) · [下一题](../377/README.md)

求相邻差值严格正负交替的最长子序列长度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/wiggle-subsequence/submissions/764046398/) | 32/32 | 0 ms | 100.00% | 19 MB | 83.28% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 记录以上升或下降结束的最长摆动序列

维护以最后一步上涨或下跌结束的两个长度。当前值比前一个大时可以延长下降序列，反之延长上升序列，相等时保持两者。

### 为什么成立

同向连续移动时，只保留更高的峰或更低的谷不会影响下一次反向延长。出现方向变化时，上一个极值正好可作为转折点多贡献一项。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

单个元素是长度一的序列。零差值不能当作一次方向变化。

### Python 3

```python
class Solution:
    def wiggleMaxLength(self, nums):
        up = down = 1
        for i in range(1, len(nums)):
            if nums[i] > nums[i - 1]:
                up = down + 1
            elif nums[i] < nums[i - 1]:
                down = up + 1
        return max(up, down)
```

## C++ 与 Java 的实现细节

忽略相等的相邻值，记录最后一个有效方向。连续同向变化只替换峰或谷，方向翻转才增加长度。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int wiggleMaxLength(vector<int>& nums) {
        int ans = 1, prev = 0;
        for (int i = 1; i < nums.size(); i++) {
            if (nums[i] > nums[i - 1] && prev <= 0) {
                ans++;
                prev = 1;
            } else if (nums[i] < nums[i - 1] && prev >= 0) {
                ans++;
                prev = -1;
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int wiggleMaxLength(int[] nums) {
        int ans = 1, prev = 0;
        for (int i = 1; i < nums.length; i++) {
            if (nums[i] > nums[i - 1] && prev <= 0) {
                ans++;
                prev = 1;
            } else if (nums[i] < nums[i - 1] && prev >= 0) {
                ans++;
                prev = -1;
            }
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
