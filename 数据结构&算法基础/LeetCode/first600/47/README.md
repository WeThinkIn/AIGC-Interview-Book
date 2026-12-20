# 47. 全排列 II

中等 · 算法 · [原题](https://leetcode.cn/problems/permutations-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../46/README.md) · [下一题](../48/README.md)

生成包含重复元素的数组的所有不同排列。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/permutations-ii/submissions/764034105/) | 33/33 | 5 ms | 47.83% | 19.7 MB | 32.33% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/permutations-ii/submissions/764041121/) | 33/33 | 1 ms | 96.58% | 19 MB | 99.93% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 每层按不同数值分支

先统计各个数的剩余份数。递归选择下一项时，只遍历不同的值。取走一份、递归，再恢复这一份。

### 为什么成立

同一层的每个选择对应唯一的下一项。所有剩余数量为正的值都会被尝试，因而每种合法排列都对应唯一一条路径。d 是不同值数，T 是搜索节点数，Z 是排列数。

时间复杂度为 `O(d·T + n·Z)`，辅助空间为 `O(n) 不含输出`。

### 边界条件

保存答案时必须复制当前路径。若直接记录列表引用，后续弹栈会清空已经保存的答案。

### Python 3 · 基础解

```python
from collections import Counter


class Solution:
    def permuteUnique(self, nums: list[int]) -> list[list[int]]:
        left = Counter(nums)
        keys = tuple(left)
        path, result = [], []

        def visit():
            if len(path) == len(nums):
                result.append(path.copy())
                return
            for x in keys:
                if left[x]:
                    left[x] -= 1
                    path.append(x)
                    visit()
                    path.pop()
                    left[x] += 1

        visit()
        return result
```

## 只在首个同值元素之前插入

每次引入一个值 x，在旧排列里依次试插。遇到第一个 x，允许在它之前插入，随后停止。

从任一新排列删除最左侧的 x，唯一确定它来自哪个旧排列以及插入位置。这个位置一定在允许区间内，所以既不重也不漏。

时间为 O(∑ kPₖ)，Pₖ 是前 k 个数的不同排列数，辅助空间为 O(max kPₖ)，计中间排列。若没有旧的 x，末尾也是合法插入点。逐层构造会同时持有两层排列。

### Python 3 · 对照解

```python
class Solution:
    def permuteUnique(self, nums):
        ans = [[]]
        for x in nums:
            nxt = []
            for row in ans:
                for i in range(len(row) + 1):
                    nxt.append(row[:i] + [x] + row[i:])
                    if i < len(row) and row[i] == x:
                        break
            ans = nxt
        return ans
```

## C++ 与 Java 的实现细节

C++ 从排序后的最小字典序开始逐个取严格更大的排列。Java 回溯时要求相同数字按下标先后被使用，避免交换等值位置产生重复答案。最坏时间 O(n·n!)，Java 辅助空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<vector<int>> permuteUnique(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        vector<vector<int>> out;
        do {
            out.push_back(nums);
        } while (next_permutation(nums.begin(), nums.end()));
        return out;
    }
};
```

### Java

```java
class Solution {
    private void perm(int[] nums, boolean[] used, List<Integer> path, List<List<Integer>> out) {
        if (path.size() == nums.length) {
            out.add(new ArrayList<>(path));
            return;
        }
        for (int i = 0; i < nums.length; i++) {
            if (used[i] || (i > 0 && nums[i] == nums[i - 1] && !used[i - 1]))
                continue;
            used[i] = true;
            path.add(nums[i]);
            perm(nums, used, path, out);
            path.remove(path.size() - 1);
            used[i] = false;
        }
    }

    public List<List<Integer>> permuteUnique(int[] nums) {
        Arrays.sort(nums);
        List<List<Integer>> out = new ArrayList<>();
        perm(nums, new boolean[nums.length], new ArrayList<>(), out);
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 32 组、对照解 通过 2 + 32 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
