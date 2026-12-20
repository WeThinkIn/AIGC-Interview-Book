# 209. 长度最小的子数组

中等 · 算法 · [原题](https://leetcode.cn/problems/minimum-size-subarray-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../208/README.md) · [下一题](../210/README.md)

在正整数数组中找出和至少为目标值的最短非空连续段长度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minimum-size-subarray-sum/submissions/764039657/) | 23/23 | 17 ms | 73.57% | 30.3 MB | 12.61% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在满足下界时收缩正数窗口

扩展右边界并维护窗口和。一旦达到目标，就记录长度并删掉左端，直到窗口重新低于目标。

### 为什么成立

所有元素都是正数。删除左端只会减小总和，已经满足约束的左端以后只可能形成更长的窗口，因此可以永久丢弃。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

没有满足条件的区间返回零。若存在负数，这一收缩规则就失去单调性。

### Python 3

```python
class Solution:
    def minSubArrayLen(self, target, nums):
        left = total = 0
        best = len(nums) + 1
        for right, x in enumerate(nums):
            total += x
            while total >= target:
                if right - left + 1 < best:
                    best = right - left + 1
                total -= nums[left]
                left += 1
        return best if best <= len(nums) else 0
```

## C++ 与 Java 的实现细节

正数让窗口和随右端扩张而增加。每次达标就不断移走左端，最后一次达标的位置给出该右端的最短窗口。两个指针各走一遍，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int minSubArrayLen(int target, vector<int>& nums) {
        int left = 0, sum = 0, best = nums.size() + 1;
        for (int i = 0; i < nums.size(); i++) {
            sum += nums[i];
            while (sum >= target) {
                best = min(best, i - left + 1);
                sum -= nums[left++];
            }
        }
        return best > nums.size() ? 0 : best;
    }
};
```

### Java

```java
class Solution {
    public int minSubArrayLen(int target, int[] nums) {
        int left = 0, sum = 0, best = nums.length + 1;
        for (int i = 0; i < nums.length; i++) {
            sum += nums[i];
            while (sum >= target) {
                best = Math.min(best, i - left + 1);
                sum -= nums[left++];
            }
        }
        return best > nums.length ? 0 : best;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
