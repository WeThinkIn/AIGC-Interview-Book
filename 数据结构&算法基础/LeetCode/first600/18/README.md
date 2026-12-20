# 18. 四数之和

中等 · 算法 · [原题](https://leetcode.cn/problems/4sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../17/README.md) · [下一题](../19/README.md)

找出所有和为目标的四元组，要求下标互异且按数值组合去重。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/4sum/submissions/764033472/) | 295/295 | 11 ms | 99.72% | 19.2 MB | 41.69% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 固定两项，用双指针找剩余二元组

排序后依次选定第一项和第二项，剩余区间内用双指针求和。每层跳过同级重复值，并利用能取到的最小和与最大和排除不可能区间。

### 为什么成立

指针往右移动只会增大或保持左值，往左移动只会减小或保持右值。命中后，同一端点对应的另一端数值已经唯一确定，所以能同时越过重复段。

时间复杂度为 `O(n³)`，辅助空间为 `O(n) 排序工作区，不含输出`。

### 边界条件

四个相等的数可以同时出现在结果中。去重只跳过同一层的相同选择，不能先对整个数组去重。

### Python 3

```python
class Solution:
    def fourSum(self, nums: list[int], target: int) -> list[list[int]]:
        nums.sort()
        n = len(nums)
        answer = []
        for i in range(n - 3):
            a = nums[i]
            if i and nums[i - 1] == a:
                continue
            if a + nums[i + 1] + nums[i + 2] + nums[i + 3] > target:
                break
            if a + nums[-1] + nums[-2] + nums[-3] < target:
                continue
            for j in range(i + 1, n - 2):
                b = nums[j]
                if j > i + 1 and nums[j - 1] == b:
                    continue
                remaining = target - a - b
                if nums[j + 1] + nums[j + 2] > remaining:
                    break
                if nums[-1] + nums[-2] < remaining:
                    continue
                lo, hi = j + 1, n - 1
                while lo < hi:
                    value = nums[lo] + nums[hi]
                    if value < remaining:
                        lo += 1
                    elif value > remaining:
                        hi -= 1
                    else:
                        x, y = nums[lo], nums[hi]
                        answer.append([a, b, x, y])
                        while lo < hi and nums[lo] == x:
                            lo += 1
                        while lo < hi and nums[hi] == y:
                            hi -= 1
        return answer
```

## C++ 与 Java 的实现细节

先固定前两个数，按剩余最小、最大两数和剪枝，再夹逼搜索另外两项。每层都跳过相同值，差值与和用 64 位整数。时间 O(n³)，额外空间主要是排序栈。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> fourSum(vector<int>& nums, int target) {
        sort(nums.begin(), nums.end());
        vector<vector<int>> out;
        int n = nums.size();
        for (int i = 0; i + 3 < n; i++) {
            if (i > 0 && nums[i] == nums[i - 1]) continue;
            for (int j = i + 1; j + 2 < n; j++) {
                if (j > i + 1 && nums[j] == nums[j - 1]) continue;
                long long need = (long long)target - nums[i] - nums[j];
                if ((long long)nums[j + 1] + nums[j + 2] > need) break;
                if ((long long)nums[n - 2] + nums[n - 1] < need) continue;
                int l = j + 1, r = n - 1;
                while (l < r) {
                    long long sum = (long long)nums[l] + nums[r];
                    if (sum < need)
                        l++;
                    else if (sum > need)
                        r--;
                    else {
                        int x = nums[l], y = nums[r];
                        out.push_back({nums[i], nums[j], x, y});
                        while (l < r && nums[l] == x) l++;
                        while (l < r && nums[r] == y) r--;
                    }
                }
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<List<Integer>> fourSum(int[] nums, int target) {
        Arrays.sort(nums);
        List<List<Integer>> out = new ArrayList<>();
        int n = nums.length;
        for (int i = 0; i + 3 < n; i++) {
            if (i > 0 && nums[i] == nums[i - 1])
                continue;
            for (int j = i + 1; j + 2 < n; j++) {
                if (j > i + 1 && nums[j] == nums[j - 1])
                    continue;
                long need = (long) target - nums[i] - nums[j];
                if ((long) nums[j + 1] + nums[j + 2] > need)
                    break;
                if ((long) nums[n - 2] + nums[n - 1] < need)
                    continue;
                int l = j + 1, r = n - 1;
                while (l < r) {
                    long sum = (long) nums[l] + nums[r];
                    if (sum < need)
                        l++;
                    else if (sum > need)
                        r--;
                    else {
                        int x = nums[l], y = nums[r];
                        out.add(Arrays.asList(nums[i], nums[j], x, y));
                        while (l < r && nums[l] == x) l++;
                        while (l < r && nums[r] == y) r--;
                    }
                }
            }
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
