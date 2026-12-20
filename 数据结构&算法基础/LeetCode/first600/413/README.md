# 413. 等差数列划分

中等 · 算法 · [原题](https://leetcode.cn/problems/arithmetic-slices/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../412/README.md) · [下一题](../414/README.md)

统计长度至少为三的连续等差子数组数目。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/arithmetic-slices/submissions/764048474/) | 16/16 | 0 ms | 100.00% | 19 MB | 95.67% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 累计以当前位置结束的等差段

相邻两段差值相等时，把以上一个元素结束的所有等差段向右延长，并新添一个长度为三的段。否则将当前段数清零。

### 为什么成立

每个合法子数组唯一对应一个右端点。能结束于此处的长段去掉最后一项后仍是合法段，另加唯一的三项段，递推完整。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

只统计连续片段。公差为零或负数也满足条件。

### Python 3

```python
class Solution:
    def numberOfArithmeticSlices(self, nums):
        ans = tail = 0
        for i in range(2, len(nums)):
            if nums[i] - nums[i - 1] == nums[i - 1] - nums[i - 2]:
                tail += 1
                ans += tail
            else:
                tail = 0
        return ans
```

## C++ 与 Java 的实现细节

相邻差值相等时，所有以上一位置结尾的等差片段都能延长，再新增一个长度三的片段。差值变化就重置计数。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int numberOfArithmeticSlices(vector<int>& nums) {
        int ans = 0, count = 0;
        for (int i = 2; i < nums.size(); i++) {
            count = nums[i] - nums[i - 1] == nums[i - 1] - nums[i - 2] ? count + 1 : 0;
            ans += count;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int numberOfArithmeticSlices(int[] nums) {
        int ans = 0, count = 0;
        for (int i = 2; i < nums.length; i++) {
            count = nums[i] - nums[i - 1] == nums[i - 1] - nums[i - 2] ? count + 1 : 0;
            ans += count;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
