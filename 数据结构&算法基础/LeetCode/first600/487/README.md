# 487. 最大连续1的个数 II

中等 · 算法 · [原题](https://leetcode.cn/problems/max-consecutive-ones-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../486/README.md) · [下一题](../488/README.md)

在最多翻转一个零的条件下求最长连续一长度。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0487.Max%20Consecutive%20Ones%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 只记录上一个零的位置

顺次读取元素，每遇到一个零，就把窗口左端移到前一个零之后，再更新当前零的位置。

### 为什么成立

以当前位置结尾的合法窗口必须排除倒数第二个零，从它之后开始恰好是可取的最长窗口。比较所有右端点即可。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

初始下标用 −1，使第一个零仍能包含全部前缀。全程无需回看输入，也能处理数据流。

### Python 3

```python
class Solution:
    def findMaxConsecutiveOnes(self, nums):
        left = best = 0
        last = -1
        for i, v in enumerate(nums):
            if v == 0:
                left = last + 1
                last = i
            best = max(best, i - left + 1)
        return best
```

## C++ 与 Java 的实现细节

窗口内最多容纳一个零。每次读到零，把左边界移到上一个零之后，保留当前零作为唯一可翻转位。每个位置只读一次，时间 O(n)，空间 O(1)，也可处理流式输入。

### C++

```cpp
class Solution {
public:
    int findMaxConsecutiveOnes(vector<int>& nums) {
        int last = -1, left = 0, best = 0;
        for (int i = 0; i < nums.size(); i++) {
            if (nums[i] == 0) {
                left = last + 1;
                last = i;
            }
            best = max(best, i - left + 1);
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int findMaxConsecutiveOnes(int[] nums) {
        int last = -1, left = 0, best = 0;
        for (int i = 0; i < nums.length; i++) {
            if (nums[i] == 0) {
                left = last + 1;
                last = i;
            }
            best = Math.max(best, i - left + 1);
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 1023 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
