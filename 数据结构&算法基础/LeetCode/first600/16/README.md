# 16. 最接近的三数之和

中等 · 算法 · [原题](https://leetcode.cn/problems/3sum-closest/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../15/README.md) · [下一题](../17/README.md)

选择三个不同位置，使其和与目标的距离最小，返回这个和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/3sum-closest/submissions/764033414/) | 110/110 | 5 ms | 89.05% | 19.2 MB | 45.96% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用最小和与最大和缩小双指针范围

先排序。固定第一项后，计算余下两项能得到的上下界。目标在区间内时，从两端向中间移动，每次保留迄今最接近目标的和。

### 为什么成立

和偏小时，固定左端再缩小右端只会离目标更远，因而可以淘汰当前左端。和偏大时同理。最小和也随首项单调增加，一旦不小于目标即可结束。

时间复杂度为 `O(n²)`，辅助空间为 `O(n) 排序工作区`。

### 边界条件

返回的是三个数的和。排序会改变输入顺序，重复值仍可来自不同位置。

### Python 3

```python
class Solution:
    def threeSumClosest(self, nums: list[int], target: int) -> int:
        nums.sort()
        best = sum(nums[:3])
        n = len(nums)
        for i in range(n - 2):
            if i and nums[i] == nums[i - 1]:
                continue
            x = nums[i]
            lower = x + nums[i + 1] + nums[i + 2]
            if lower >= target:
                return lower if lower - target < abs(best - target) else best
            upper = x + nums[-1] + nums[-2]
            if upper <= target:
                if target - upper < abs(best - target):
                    best = upper
                continue
            left, right = i + 1, n - 1
            while left < right:
                value = x + nums[left] + nums[right]
                if abs(value - target) < abs(best - target):
                    best = value
                if value < target:
                    left += 1
                elif value > target:
                    right -= 1
                else:
                    return value
        return best
```

## C++ 与 Java 的实现细节

对排序数组固定第一项，双指针按当前总和与目标的大小关系排除候选。每次移动前更新绝对差最小的真实三数和，时间 O(n²)，额外空间来自排序。

### C++

```cpp
class Solution {
public:
    int threeSumClosest(vector<int>& nums, int target) {
        sort(nums.begin(), nums.end());
        int n = nums.size(), best = nums[0] + nums[1] + nums[2];
        for (int i = 0; i + 2 < n; i++) {
            if (i > 0 && nums[i] == nums[i - 1]) continue;
            int l = i + 1, r = n - 1;
            while (l < r) {
                int sum = nums[i] + nums[l] + nums[r];
                if (abs(sum - target) < abs(best - target)) best = sum;
                if (sum < target)
                    l++;
                else if (sum > target)
                    r--;
                else
                    return target;
            }
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int threeSumClosest(int[] nums, int target) {
        Arrays.sort(nums);
        int n = nums.length, best = nums[0] + nums[1] + nums[2];
        for (int i = 0; i + 2 < n; i++) {
            if (i > 0 && nums[i] == nums[i - 1])
                continue;
            int l = i + 1, r = n - 1;
            while (l < r) {
                int sum = nums[i] + nums[l] + nums[r];
                if (Math.abs(sum - target) < Math.abs(best - target))
                    best = sum;
                if (sum < target)
                    l++;
                else if (sum > target)
                    r--;
                else
                    return target;
            }
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
