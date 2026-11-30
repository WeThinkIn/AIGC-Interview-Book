# 通用AIGC算法岗高频面试题

> 收纳旧板块中无法明确归属到单一公司的手撕算法题、笔试题型和通用代码模板。

## 已收录面试题

- [2026-11-28 Java后端与Agent开发50道高频面试题详解](#general-java-agent-20261128-956136694514778112)

## 大厂高频手撕算法题

<h2 id="1.实现快速排序代码">1.实现快速排序代码</h2>
快速排序（Quick Sort）是一种高效的排序算法，由C. A. R. Hoare在1960年提出。它是一种分治法（Divide and Conquer）策略的典型应用。

### 快速排序的原理：

1. **选择基准值（Pivot）**：
   快速排序首先从数组中选择一个元素作为基准值，这个值称为“pivot”。选择的方法可以多样，如选择第一个元素、最后一个元素、中间元素或随机元素。

2. **分区操作**：
   数组被分为两个部分，使得：
   - 左边部分的所有元素都不大于基准值，
   - 右边部分的所有元素都不小于基准值。
   
   此时，基准值处于整个数组中的最终位置。

3. **递归排序**：
   递归地对基准左侧和右侧的两个子数组进行快速排序，直到子数组的长度为1或0，此时数组已经完全排序。

快速排序主要有两种实现方式，分别是递归方式和迭代方式。

下面我们首先来看一下递归方式实现的快速排序的代码：

### Python代码实现（递归版本）：
以下是快速排序的一个简单Python实现，其中使用了Lomuto分区方案：

```python
def quick_sort(arr):
    def partition(low, high):
        pivot = arr[high]
        i = low - 1
        for j in range(low, high):
            if arr[j] <= pivot:
                i += 1
                arr[i], arr[j] = arr[j], arr[i]
        arr[i + 1], arr[high] = arr[high], arr[i + 1]
        return i + 1

    def quick_sort_recursive(low, high):
        if low < high:
            pi = partition(low, high)
            quick_sort_recursive(low, pi - 1)
            quick_sort_recursive(pi + 1, high)

    quick_sort_recursive(0, len(arr) - 1)
    return arr

# 测试用例
test_cases = [
    [10, 7, 8, 9, 1, 5],
    [1, 2, 3, 4, 5],
    [5, 4, 3, 2, 1],
    [],
    [1],
    [11, 11, 11, 11]
]

# 展示排序结果
for case in test_cases:
    print(f"Original: {case}")
    print(f"Sorted: {quick_sort(case)}\n")

# 代码运行结果
Original: [10, 7, 8, 9, 1, 5]
Sorted: [1, 5, 7, 8, 9, 10]

Original: [1, 2, 3, 4, 5]
Sorted: [1, 2, 3, 4, 5]

Original: [5, 4, 3, 2, 1]
Sorted: [1, 2, 3, 4, 5]

Original: []
Sorted: []

Original: [1]
Sorted: [1]

Original: [11, 11, 11, 11]
Sorted: [11, 11, 11, 11]
```

### 测试用例及其输出：
上面的代码对包含多种情况的测试用例进行了排序，包括：
- 普通未排序数组，
- 已排序数组，
- 逆序数组，
- 空数组，
- 单元素数组，
- 所有元素相同的数组。

这些测试用例涵盖了快速排序可能面临的一些典型情况，并显示了算法处理这些情况的能力。每个测试用例的输出将展示原始数组和排序后的数组，以验证排序过程的正确性。

非递归（迭代）版本的快速排序可以使用一个显式的栈来模拟递归过程。这种方法避免了递归可能带来的栈溢出问题，并直观地展示了算法的控制流程。下面是如何使用栈实现快速排序的迭代版本：

### Python代码实现（迭代版本）：
```python
def quick_sort_iterative(arr):
    if arr == []:
        return arr
    # 创建一个栈
    stack = []
    # 初始范围从0到数组长度减一
    stack.append(0)
    stack.append(len(arr) - 1)

    # 只要栈非空，就继续运行
    while stack:
        # 弹出 high 和 low
        high = stack.pop()
        low = stack.pop()

        # 使用Lomuto分区方案
        pivot = arr[high]
        i = low - 1
        for j in range(low, high):
            if arr[j] <= pivot:
                i += 1
                arr[i], arr[j] = arr[j], arr[i]
        # 交换pivot到正确位置
        i += 1
        arr[i], arr[high] = arr[high], arr[i]
        pi = i

        # 如果有左子数组，将其范围入栈
        if pi - 1 > low:
            stack.append(low)
            stack.append(pi - 1)
        
        # 如果有右子数组，将其范围入栈
        if pi + 1 < high:
            stack.append(pi + 1)
            stack.append(high)

    return arr

# 测试用例
test_cases = [
    [10, 7, 8, 9, 1, 5],
    [1, 2, 3, 4, 5],
    [5, 4, 3, 2, 1],
    [],
    [1],
    [11, 11, 11, 11]
]

# 展示排序结果
for case in test_cases:
    print(f"Original: {case}")
    print(f"Sorted: {quick_sort_iterative(case)}\n")

# 代码运行结果
Original: [10, 7, 8, 9, 1, 5]
Sorted: [1, 5, 7, 8, 9, 10]

Original: [1, 2, 3, 4, 5]
Sorted: [1, 2, 3, 4, 5]

Original: [5, 4, 3, 2, 1]
Sorted: [1, 2, 3, 4, 5]

Original: []
Sorted: []

Original: [1]
Sorted: [1]

Original: [11, 11, 11, 11]
Sorted: [11, 11, 11, 11]
```

在迭代版本的快速排序中，我们使用了栈来保存将要处理的子数组的索引。这种方法模拟了递归调用栈的行为：
- 首先，将整个数组的起始和结束索引推入栈中。
- 然后，使用一个循环，直到栈为空，在每次迭代中：
  - 从栈中弹出一个子数组的界限（`high` 和 `low`）。
  - 执行分区操作，确定 `pivot` 的最终位置。
  - 根据 `pivot` 的位置，决定是否将左子数组或右子数组的索引范围推回栈中。

这种迭代方法避免了递归的深度调用，特别是对于那些可能导致递归深度很深的大数组来说，是一个更稳定的选择。

迭代版本的快速排序在时间复杂度和空间复杂度上的表现与递归版本相似，但有一些关键的实现细节差异：

### 时间复杂度
- **最佳和平均情况**：对于平均分布的数据，快速排序的时间复杂度通常是 $O(n \log n)$。这是因为每次分区大约将数组分成两半，需要递归或迭代地应用这一过程大约 $\log n$ 次。
- **最坏情况**：在最坏的情况下，如果每次选择的基准都是最小或最大的元素，快速排序的时间复杂度会退化到 $O(n^2)$。这种情况在数组已经基本有序的情况下可能发生（完全正序或完全逆序），每次分区操作只能减少一个元素。

### 空间复杂度
- **递归版本**：递归版本的快速排序在最坏情况下的空间复杂度可以达到 $O(n)$，这是由递归调用栈深度决定的。在平均情况下，由于递归的深度接近 $\log n$，其空间复杂度是 $O(\log n)$。
- **迭代版本**：迭代版本使用一个显式的栈来存储未处理的子数组的界限。虽然这避免了函数调用的开销，但栈的空间使用仍然可以在最坏情况下达到 $O(n)$，特别是当数组几乎有序时，可能需要将许多小的子数组范围推入栈。在平均情况下，空间复杂度通常也是 $O(\log n)$，因为每次都将数组大致分成两部分。

### 稳定性
- **不稳定排序**：相等的元素可能由于分区而交换其原始顺序。

### 实用性和选择
尽管迭代版本避免了递归的潜在栈溢出问题，它在空间和时间上的复杂度与递归版本相似。选择递归还是迭代版本通常取决于具体的应用场景以及对栈溢出的考虑。迭代版本更适合于那些对栈空间使用有严格限制的环境，例如嵌入式系统或者非常大的数据集处理。

在实际应用中，可以通过随机选择基准值或使用“三数取中”法来选择基准值，以避免最坏情况的发生，从而使得快速排序的性能更加稳定。此外，对于小数组，可以切换到插入排序以提高效率，因为小数组上的插入排序可能比快速排序更快。这种组合策略在实际库中如C++的STL中被广泛应用。

<h2 id="3.查找数组元素三数之和">3.查找数组元素三数之和</h2>

**题目描述**：
~~~
给定一个包含n个整数的数组`nums`，判断`nums`中是否存在三个元素`a`，`b`，`c`，使得`a + b + c = 0`？请找出所有和为0且不重复的三元组。

示例 1：
输入：nums = [-1, 0, 1, 2, -1, -4]
输出：[[-1, -1, 2], [-1, 0, 1]]

示例 2：
输入：nums = [-1, 2]
输出：[]

示例 3：
输入：nums = [0]
输出：[]
~~~

### 解题思路

1. **排序**：首先对数组进行排序，这样可以方便后续的去重和双指针查找。
2. **遍历数组**：固定一个元素，然后使用双指针法在剩余的元素中查找另外两个元素，使得它们的和为0。
3. **去重**：在遍历和查找过程中，需要注意去重，避免重复的三元组。

### 代码实现
```python
def three_sum(nums):
    nums.sort()
    result = []
    n = len(nums)
    
    for i in range(n):
        if nums[i] > 0:
            break
        if i > 0 and nums[i] == nums[i-1]:
            continue
        
        left, right = i + 1, n - 1
        while left < right:
            total = nums[i] + nums[left] + nums[right]
            if total < 0:
                left += 1
            elif total > 0:
                right -= 1
            else:
                result.append([nums[i], nums[left], nums[right]])
                while left < right and nums[left] == nums[left + 1]:
                    left += 1
                while left < right and nums[right] == nums[right - 1]:
                    right -= 1
                left += 1
                right -= 1
    
    return result
```

<h2 id="4.编辑距离">4.编辑距离</h2>

### 题目内容

求两个单词的编辑距离：给你两个单词 `word1` 和 `word2`，请返回将 `word1` 转换成 `word2` 所使用的最少操作数。

已知你可以对一个单词进行如下三种操作：

- 插入一个字符
- 删除一个字符
- 替换一个字符

输入：

```markdown
word1 = "horse"
word2 = "ros"
```

输出：

```markdown
3
```

解释：

```markdown
horse -> rorse (将 'h' 替换为 'r')
rorse -> rose (删除 'r')
rose -> ros (删除 'e')
```

### 解题思路

这道题可以使用动态规划来解决。我们定义一个二维数组 `dp`，其中 `dp[i][j]` 表示将 `word1` 的前 `i` 个字符转换成 `word2` 的前 `j` 个字符所需的最少操作数。

初始化：

- `dp[0][j] = j`：将空字符串转换成 `word2` 的前 `j` 个字符需要 `j` 次插入操作。
- `dp[i][0] = i`：将 `word1` 的前 `i` 个字符转换成空字符串需要 `i` 次删除操作。

状态转移方程：

- 如果 `word1[i-1] == word2[j-1]`，则 `dp[i][j] = dp[i-1][j-1]`。
- 如果 `word1[i-1] != word2[j-1]`，则 `dp[i][j] = min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1]) + 1`，分别对应删除、插入和替换操作。

最终结果：

- `dp[m][n]`，其中 `m` 是 `word1` 的长度，`n` 是 `word2` 的长度。

### 代码实现
```python
def minDistance(word1, word2):
    m, n = len(word1), len(word2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if word1[i - 1] == word2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]) + 1

    return dp[m][n]

# 测试
word1 = "horse"
word2 = "ros"
print(minDistance(word1, word2))  # 输出: 3
```

<h2 id="5.岛屿数量">5.岛屿数量</h2>

### 题目内容

给你一个由‘1’（陆地）和‘0’（水）组成的二维网格，请你计算网格中岛屿的数量。岛屿总是被水包围，并且每座岛屿只能由水平方向和/或竖直方向上相邻的陆地连接形成。此外，你可以假设该网格的四条边均被水包围。

**示例 1:**

输入: grid = [
["1","1","1","1","0"],
["1","1","0","1","0"],
["1","1","0","0","0"],
["0","0","0","0","0"]
]

输出: 1

### 解题思路

这道题可以使用深度优先搜索（DFS）算法来解决。具体步骤如下：

1. 遍历整个网格，当遇到一个陆地（'1'）时，进行深度优先搜索，将与之相连的所有陆地都标记为已访问（可以将其值改为'0'）。
2. 每次进行一次深度优先搜索，就意味着发现了一个新的岛屿，因此岛屿计数器加1。
3. 最后返回岛屿计数器的值。

### 代码实现
```python
def numIslands(grid):
    if not grid:
        return 0

    def dfs(grid, i, j):
        if i < 0 or i >= len(grid) or j < 0 or j >= len(grid[0]) or grid[i][j] == '0':
            return
        grid[i][j] = '0'
        dfs(grid, i + 1, j)
        dfs(grid, i - 1, j)
        dfs(grid, i, j + 1)
        dfs(grid, i, j - 1)

    count = 0
    for i in range(len(grid)):
        for j in range(len(grid[0])):
            if grid[i][j] == '1':
                dfs(grid, i, j)
                count += 1
    return count

# 示例
grid = [
  ["1","1","1","1","0"],
  ["1","1","0","1","0"],
  ["1","1","0","0","0"],
  ["0","0","0","0","0"]
]

print(numIslands(grid))  # 输出: 1
```

<h2 id="6.零钱兑换问题">6.零钱兑换问题</h2>

###题目描述：

给你一个整数数组 `coins`，表示不同面额的硬币；以及一个整数 `amount`，表示总金额。计算并返回可以凑成总金额所需的最少的硬币个数。如果没有任何一种硬币组合能组成总金额，返回 `-1`。你可以认为每种硬币的数量是无限的。

输入：coins = [1, 2, 5], amount = 11
输出：3
解释：11 = 5 + 5 + 1

输入：coins = [2], amount = 3
输出：-1

### 解题思路

这是一个典型的动态规划问题。我们可以使用一个数组 `dp`，其中 `dp[i]` 表示凑成金额 `i` 所需的最少硬币个数。初始化时，`dp[0]` 设为 0，其他元素设为一个较大的值（例如 `amount + 1`），表示不可能凑成的金额。

然后，我们遍历每个金额 `i` 从 1 到 `amount`，对于每个金额 `i`，我们再遍历每个硬币面额 `coin`，如果 `coin` 小于等于 `i`，则更新 `dp[i]` 为 `min(dp[i], dp[i - coin] + 1)`。

最后，如果 `dp[amount]` 仍然是一个较大的值，说明无法凑成该金额，返回 `-1`；否则返回 `dp[amount]`。

### 代码实现
```python
def coinChange(coins, amount):
    dp = [amount + 1] * (amount + 1)
    dp[0] = 0

    for i in range(1, amount + 1):
        for coin in coins:
            if coin <= i:
                dp[i] = min(dp[i], dp[i - coin] + 1)

    return dp[amount] if dp[amount] != amount + 1 else -1

# 测试用例
print(coinChange([1, 2, 5], 11))  # 输出：3
print(coinChange([2], 3))        # 输出：-1
```

<h2 id="7.二叉树的最近公共祖先">7.二叉树的最近公共祖先</h2>

###题目描述：
给定一个二叉树，找到该树中两个指定节点的最近公共祖先。
百度百科中最近公共祖先的定义为：
“对于有根树T的两个节点p、q，最近公共祖先表示为一个节点 x，满足x是p、q的祖先且 x 的深度尽可能大（一个节点也可以是它自己的祖先）。’

示例 1：
输入：root = [3,5,1,6,2,0,8,null,7,4], p = 5, q = 1

### 解题思路

1. **递归法**：从根节点开始递归遍历二叉树，判断当前节点是否是p或q，如果是，则返回当前节点。
2. 如果当前节点的左子树和右子树都返回非空节点，则当前节点就是最近公共祖先。
3. 如果左子树或右子树返回非空节点，则返回该节点。

### 代码实现

```python
class TreeNode:
    def __init__(self, x):
        self.val = x
        self.left = None
        self.right = None

def lowestCommonAncestor(root, p, q):
    if not root or root == p or root == q:
        return root
    
    left = lowestCommonAncestor(root.left, p, q)
    right = lowestCommonAncestor(root.right, p, q)
    
    if left and right:
        return root
    elif left:
        return left
    else:
        return right

# 示例用法
# 构建二叉树
root = TreeNode(3)
root.left = TreeNode(5)
root.right = TreeNode(1)
root.left.left = TreeNode(6)
root.left.right = TreeNode(2)
root.right.left = TreeNode(0)
root.right.right = TreeNode(8)
root.left.right.left = TreeNode(7)
root.left.right.right = TreeNode(4)

p = root.left
q = root.right

result = lowestCommonAncestor(root, p, q)
print(result.val)  # 输出: 3
```

<h2 id="8.两数之和">8.两数之和</h2>

### 题目内容

给定一个已按照升序排列的整数数组 `numbers`，请你从数组中找出两个数满足相加之和等于目标数 `target`。函数应该以长度为 2 的整数数组的形式返回这两个数的下标值。`numbers` 的下标从 0 开始计数，所以答案数组应当满足 `0 <= answer[0] < answer[1] < numbers.length`。

假设数组中存在且只存在一对符合条件的数字，同时一个数字不能使用两次。

**示例 1:**

输入: numbers = [1,2,4,6,10], target = 8
输出: [1,3]
解释: 2 与 6 之和等于目标数 8。因此 index1 = 1，index2 = 3。

**示例 2:**

输入: numbers = [2,3,4], target = 6
输出: [0,2]

**示例 3:**

输入: numbers = [-1,0], target = -1
输出: [0,1]

### 解题思路

由于数组是升序排列的，我们可以使用双指针法来解决这个问题。具体步骤如下：

1. 初始化两个指针，一个指向数组的起始位置（left），另一个指向数组的末尾位置（right）。
2. 计算两个指针所指向的元素之和。
3. 如果和等于目标数 `target`，则返回这两个指针的下标。
4. 如果和小于目标数 `target`，则将左指针向右移动一位（left++）。
5. 如果和大于目标数 `target`，则将右指针向左移动一位（right--）。
6. 重复步骤 2-5，直到找到符合条件的两个数。

### 代码实现

```python
def two_sum(numbers, target):
    left, right = 0, len(numbers) - 1
    
    while left < right:
        current_sum = numbers[left] + numbers[right]
        
        if current_sum == target:
            return [left, right]
        elif current_sum < target:
            left += 1
        else:
            right -= 1
            
    return []

# 示例测试
print(two_sum([1,2,4,6,10], 8))  # 输出: [1, 3]
print(two_sum([2,3,4], 6))       # 输出: [0, 2]
print(two_sum([-1,0], -1))       # 输出: [0, 1]
```

## 面试笔试算法题精华

# 目录
- [二叉树经典问题](#二叉树经典问题)
- [数组经典问题（双指针、滑动窗口、二分）](#数组经典问题（双指针、滑动窗口、二分）)
- [回溯算法经典问题](#回溯算法经典问题)
- [动态规划经典问题](#动态规划经典问题)
- [基础数据结构经典问题（链表、队列、栈）](#基础数据结构经典问题（链表、队列、栈）)
- [字符串经典问题](#字符串经典问题)
- [基础图论问题](#基础图论问题)
- [基础计算几何问题](#基础计算几何问题)
- [插入排序](#插入排序)

## 二叉树经典问题

### 1. 什么是满二叉树、完全二叉树、完美二叉树、二叉搜索树和平衡二叉树？

下面逐个解释这些概念。

满二叉树（Full Binary Tree）是一种特殊的二叉树结构，**其中每个节点要么是叶子节点（没有子节点），要么有两个子节点。** 这意味着每一层上的节点都是完全填满的。

<div align="center">
    <img src='images/满二叉树.svg' alt="满二叉树示例图" />
</div>

完美二叉树（Perfect Binary Tree）是一种特殊的二叉树结构，**其中每个节点要么是叶子节点（没有子节点），要么有两个子节点，并且左右子树都完全相同。** 这意味着每一层上的节点都是完全填满的。和满二叉树最大的不同在于，完美二叉树不是节点粒度上的填满，而是层粒度上的填满。

<div align="center">
    <img src='images/完美二叉树.svg' alt="完美二叉树示例图" />
</div>

完全二叉树（Complete Binary Tree）是一种特殊的二叉树结构，**其中除了最后一层节点，其他层节点都是满的，并且最后一层节点从左向右依次排布。** 这是一种完美二叉树的弱化版本，因为完美二叉树尽管拥有很多很好的性质，但是最后一层的节点数量会指数上升。而完全二叉树是一种可以动态决定最后一层节点数量的二叉树结构，同时保证了完美二叉树的一些良好性质（平衡性），主要用于实现堆数据结构。

<div align="center">
    <img src='images/完全二叉树.svg' alt="完全二叉树示例图" />
</div>

二叉搜索树是一种有序的二叉树，其中每个节点的值都满足一定的排序规则：**对于任意一个节点，其左子树上所有节点的值都小于该节点的值，而右子树上所有节点的值都大于该节点的值。** 二叉搜索树是一种常见的数据结构，其中每一个子树也是二叉搜索树，利用这个性质可以递归构造二叉搜索树。

<div align="center">
    <img src='images/二叉搜索树.svg' alt="二叉搜索树示例图" />
</div>

平衡二叉树是一种特殊的二叉搜索树，它保持二叉树的高度尽可能小，从而确保查找、插入、删除操作的时间复杂度尽量接近 $O(\log n)$ 。平衡二叉树需要定义**平衡**规则，而由于二叉树的操作时间复杂度和树的高度直接相关，所以平衡二叉树的规则基本都是限制住树的高度。最常见的两种平衡二叉树是 AVL 树和红黑树，在 AVL 树中，任何节点的两个子树的高度差最多为 1，而红黑树更加复杂，想了解更多可以参考[深入理解红黑树](https://blog.csdn.net/m0_51156601/article/details/133272699)。

### 2. 给定节点总数 $n$ ，完全二叉树可能的最小高度是多少？

高度（从1开始）为$h$的完美二叉树有 $2^h-1$ 个节点。那么可以得到高度为 $h$ 的完全二叉树的节点数量 $n$ 满足 $2^{h-1}\le n\le 2^h-1$ 。于是给定节点数量 $n$ ，我们试图找到第一个 $h$ ，其满足 $2^h-1 \ge n$ ，那么就可以得到最小的高度 $h_{min}=\lceil\log_2(n+1)\rceil$ 。

### 3. 给定节点总数 $n$ ，这有可能是一棵满二叉树吗？

满二叉树的节点数量 $n=2*h-1$ ，所以只需要判断 $n+1$ 是否为偶数即可。

### 4. 二叉搜索树的前驱后继怎么找（迭代实现）？

下面给出二叉树的寻找前驱的迭代实现。

```python
class TreeNode:
    def __init__(self, val=0, parent=None, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right
        self.parent = parent

def find_preprocessor(root, val):
    cur = self.root
    # 找到val的位置
    while cur and cur.val != val:
        if val < cur.val:
            cur = cur.left
        else:
            cur = cur.right
    if not cur:
        return None
    if cur.left:
        # 如果存在左子树，那么前驱就是左子树的最右节点
        cur = cur.left
        while cur.right:
            cur = cur.right
        return cur
    # 否则一直往上走，直到 cur != cur.parent.left
    pa = cur.parent
    while pa and pa.left != cur:
        cur = pa
        pa = cur.parent
    return pa
```

### 5. 二叉搜索树的怎么删除一个节点？

二叉搜索树的删除操作没有那么简单，总共可以分为以下几种情况：
1. 删除的节点是叶子节点，直接删除即可。
2. 删除的节点只有一个子节点，那么直接将子节点替换到删除节点的位置即可。
3. 删除的节点有两个子节点，那么需要找到这个节点的右子树中的最小节点，将这个节点的值替换到删除节点的位置，然后删除这个最小节点即可。

<div align="center">
    <img src='images/二叉搜索树删除.svg' alt="二叉搜索树删除节点示例图" />
</div>

下面是实现的参考代码：

```python
def tranplant(root, u, v):
    # 移植子树 v 到 u 的位置，并且调整关系
    if u.parent is None:
        root = v
    elif u == u.parent.left: 
        u.parent.left = v
    else:
        u.parent.right = v
    if v:
        v.parent = u.parent

def delete(root, val):
    cur = root
    # 找到 cur 的位置
    while cur and cur.val != val:
        if val < cur.val:
            cur = cur.left
        else:
            cur = cur.right
    if not cur:
        return None
    if cur.left is None:
        tranplant(root, cur, cur.right)
    elif cur.right is None:
        tranplant(root, cur, cur.left)
    else:
        y = cur.right
        while y.left: 
            y = y.left
        if y.parent != cur:
            tranplant(root, y, y.right)
            y.right = cur.right
            y.right.parent = y
        tranplant(root, cur, y)
        y.left = cur.left
        y.left.parent = y
```

### 6. 结点数量为 $n$ 的二叉树，有多少种不同的结构？

由于不同的二叉树结构决定了递归的顺序问题（出栈和入栈），令 $1$ 表示进栈， $0$ 表示出栈，则可转化为求一个 $2n$ 位、含 $n$ 个 $1$、 $n$ 个 $0$ 的二进制数，满足从左往右扫描到任意一位时，经过的 $0$ 数不多于 $1$ 数。显然含 $n$ 个 $1$ 、 $n$ 个 $0$ 的 $2n$ 位二进制数共有 $\binom{2n}{n}$ 个，下面考虑不满足要求的数目。

假设其中不合法的序列在位置 $2m+1$ 处，此时恰好 $0$ 的数量比 $1$ 多一位，那么必然后面的有 $1$ 的数量比 $0$ 多一位，具体而言， $0$ 有 $n-m-1$ 位， $1$ 有 $n-m$ 位。我们将 $2m+2$ 及之后的序列进行反转，即可得到一个包含了 $n+1$ 个 $0$， $n-1$ 个 $1$ 的序列。注意这是一个双射的过程，即一个不合法的序列经过构造始终得到唯一的一个包含了 $n+1$ 个 $0$， $n-1$ 个 $1$ 的序列，而反过来该序列唯一对应一个不合法的序列。下面证明：

定义映射 $f$ ：从不满足条件的 $n$ 个 $1$ 和 $n$ 个 $0$ 的序列到 $n+1$ 个 $0$ 和 $n-1$ 个 $1$ 的序列。
映射 $f$ 的构造：找到第一个违反条件的位置（称为关键位置）将此位置之后的所有 $0$ 变 $1$ ， $1$ 变 $0$ 。

证明 $f$ 是单射（一对一）：

假设两个不同的不满足条件的序列 A 和 B 映射到同一个序列

- A 和 B 的关键位置必然相同（否则映射结果会不同）
- 如果 A 和 B 在关键位置之前有任何不同，映射后仍然不同
- 如果 A 和 B 在关键位置之后有任何不同，由于0和1互换，映射后仍然不同

因此，不可能有两个不同的序列映射到同一个序列。

证明 $f$ 是满射（映上）：

对于任何 $n+1$ 个 $0$ 和 $n-1$ 个 $1$ 的序列 $S$ ，从左到右扫描，必然存在一个位置， $0$ 的数量比 $1$ 的数量多2（因为总共多2个0）。这个位置就是我们寻找的关键位置，
将此位置之后的 $0$ 和 $1$ 互换，得到一个 $n$ 个 $1$ 和 $n$ 个 $0$ 的序列 $T$。 $T$ 在关键位置之前满足条件，在关键位置不满足条件，因此 $T$ 是一个不满足原条件的序列，且 $f(T) = S$ 。

证明 $f$ 的逆映射：

对于任何 $n+1$ 个 $0$ 和 $n-1$ 个 $1$ 的序列，找到 $0$ 比 $1$ 多2的位置（一定存在且唯一）。将此位置之后的 $0$ 和 $1$ 互换，这个过程是上述映射的逆过程。

证毕。

所以合法的序列（也就是二叉树不同结构数量）等于：

$$
\binom{2n}{n} - \binom{2n}{n+1}
$$

也就是卡特兰数，其实卡特兰数还满足以下的性质：

$$
C_0 = 1, C_{n+1} = \sum_{i=0}^{n} C_i C_{n-i}
$$

$C_i$ 可以看成是左子树的数量， $C_{n-i}$ 可以看成是右子树的数量，根据乘法原理即可得到总的数量。

## 数组经典问题（双指针、滑动窗口、二分）

### 1. 二分查找如何实现？开区间写法、闭区间写法？

二分查找是在有序数组中进行高效查找的简单算法，而且可以更加广义的使用在单调（非严格、严格）的函数上，于是可以得到算法模板常用的二分答案，其中最重要的事实在于证明计算的结果是具有某种单调性质的。

不同于二分查找的思想，二分查找的实现具有大量的细节。下面主要以开闭区间为依据介绍三种常见的实现。

闭区间的写法是最为经典也是最为常见的实现，其中核心的形式为 $l \le r \le n$ ，其中 $l$ 和 $r$ 分别为左右边界， $n$ 为数组长度。

我们可以定义一个函数 $f(x)$ ，如果 $f(x)$ 为真，则 $x$ 属于右侧合法区间，否则 $x$ 属于不合法区间。

如果区间的中点值 $mid=(l+r)/2$ 满足 $f(mid)$ ，那么更新 $r=mid-1$ ，否则更新 $l=mid+1$ 。

基于此，我们可以观察到两个循环不变量 $[0,l)$ 都是非法的， $(r,n-1]$ 都是合法的，而 $[l,r]$ 是待确定的，那么结束的时候也可以知道 $l$ 或者 $r+1$ 是答案。

```python
# 举一个例子，我们寻找有序数组中第一个大于等于 target 的位置
# f(x) = nums[x] >= target

def lower_bound(nums, target):
    n = len(nums)
    l, r = 0, n-1
    while l <= r: # 保证区间不为空
        mid = (l+r)//2
        if nums[mid] >= target:
            r = mid-1
        else:
            l = mid+1
    return l
```

练习题目：[在排序数组中查找元素的第一个和最后一个位置](https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/description/)

那么基于上述的闭区间的写法，我们可以推导得到等价的开区间写法和左闭右开区间写法。

对于开区间而言，我们的循环不变量就是 $[0,l]$ 都是非法的， $[r,n-1]$ 都是合法的，那么其中的 $(l,r)$ 是不确定的。

```python
# 开区间写法

def lower_bound(nums, target):
    n = len(nums)
    l, r = -1, n  # 注意这里 l, r 的取值范围, l = l-1, r = r+1
    while l+1 < r:
        mid = (l+r)//2
        if nums[mid] >= target:
            r = mid
        else:
            l = mid
    return r
```

对于左闭右开区间而言，循环不变量就变成了 $[0,l)$ 是非法的， $[r,n-1]$ 都是合法的，那么其中的 $[l,r)$ 是不确定的。

```python
# 左闭右开写法

def lower_bound(nums, target):
    n = len(nums)
    l, r = 0, n
    while l < r:
        mid = (l+r)//2
        if nums[mid] >= target:
            r = mid
        else:
            l = mid+1
    return l # l == r
```

### 2. 滑动窗口算法与二分答案算法

题目：假设有一个长度为 $n$ 的非负整数的数组，我们需要找到其中和不大于 $sum$ 的最长子数组的长度。

上述题目是最经典的滑动窗口算法和二分答案算法的应用。先讲其中的二分答案算法。

首先我们可以知道非负整数子数组的和总是越长和就越大，不会因为增加了长度反而和变小了。那么假设我们找到了一个长度为 $L$ 的子数组，我们是否可以找到一个大小介于 $[0,L)$ 的子数组呢？显然可以，因为我们只需要不断减少这个子数组的长度即可。因此我们可以知道这个答案是具有单调性质的，可以使用二分的方法加速寻找答案。

```python
# 使用二分答案算法

def get_longgest_subarray(nums, sum):
    n = len(nums)
    pre = [0] * (n+1)
    for i in range(1, n+1):
        pre[i] = pre[i-1] + nums[i-1]
    def check(val) -> bool:
        # 检查是否存在一个长度为val的合法子数组
        nonlocal pre
        for i in range(1, n-val+2):
            # [i, i+val-1]
            if pre[i+val-1] - pre[i-1] <= sum:
                return True
        return False
    
    l, r = -1, n+1 # 开区间写法
    while l+1 < r:
        mid = (l+r)//2
        if check(mid):
            l = mid            
        else:
            r = mid
    return l  # 根据循环不变量 [0,l] 是合法的
```

使用了二分答案之后可以很明显感受到一点：这个最长的子数组是不是可以动态维护？比如说对于以 $nums[i]$ 结尾的子数组，我们知道了它的左边界最远为 $left$ ，那么对于以 $nums[i+1]$ 结尾的子数组，它的最远左边界能够是多少呢？因为刚才已经推导过了，对于长度越长的子数组，和会保持不减，所以其左边界最远就是 $left$ ，这可以使用反证法证明，这里就不啰嗦了。因此我们可以使用两个指针维护当前的最大子数组长度，也就是经典的双指针算法。

```python
# 双指针（滑动窗口）

def get_longgest_subarray(nums, sum):
    n = len(nums)
    l, s = 0, 0
    ans = 0
    for i in range(n):
        s += nums[i]
        while s > sum:
            s -= nums[l]
            l += 1
        if i - l + 1 > ans:
            ans = i - l + 1
    return ans
```

二分答案经常用来解决一种答案具有单调性质的问题，而根据计算复杂度理论，检查是否成立比求解简单。而滑动窗口算法则是一种全局的优化，本质上是动态规划的思想。二分答案在面试算法题中是一种非常重要的算法。

## 回溯算法经典问题

回溯算法是一种通过穷举所有可能的解来求解问题的方法，广泛应用于各种经典的数学和计算机科学问题中。在面试中也是比较容易考察到的算法题目类型。而这种算法由于基于搜索，因此有很强的套路，需要熟练掌握。这类题目在思考的过程中可以遵循下面的思考步骤：

1. 确定搜索的空间。
2. 确定搜素的策略。
3. 确定搜素的终止条件。

### 枚举子集

定义：给定一个集合，求出其所有子集（或者统计其信息）。

子集问题的核心在于每个元素都有两种状态：要么被选入当前子集，要么不被选入。因此，子集问题的规模为 $2^n$ ，即每个元素的选择组合。

练习题目1：[17. 电话号码的字母组合](https://leetcode.cn/problems/letter-combinations-of-a-phone-number/description/)

分析一下题目，我们对于其中的每一个数字按键都有多种选择，形式上如果我们知道了按键长度，是可以使用迭代方法获取所有方案的，但是由于我们不知道按键的长度，这个时候就需要回溯算法来实现动态的搜索。

```python
choice = ["", "", "abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"]

class Solution:
    def letterCombinations(self, digits: str) -> List[str]:
        n = len(digits)
        ans = []
        cur = [''] * n
        if n == 0:
            return ans
        def dfs(i):
            if i == n: # 确定好终止条件，这是很重要的，防止无限递归
                ans.append(''.join(cur))
                return
            for num in choice[int(digits[i])]:
                cur[i] = num
                dfs(i+1)
        dfs(0)
        return ans
```

练习题目2：[78. 子集](https://leetcode.cn/problems/subsets/description/)

对于每一个数字我们可以选或者不选，因为每一个元素都是不相同的，所以这保证了所有方案的独立性，不需要去重。

```python
class Solution:
    def subsets(self, nums: List[int]) -> List[List[int]]:
        n = len(nums)
        ans = []
        cur = []
        def dfs(i):
            if i == n:
                ans.append(cur.copy())
                return
            # 选择
            cur.append(nums[i])
            dfs(i+1)
            # 回溯
            cur.pop()

            # 不选择
            dfs(i+1)
        dfs(0)
        return ans
```

练习题目3：[131. 分割回文串](https://leetcode.cn/problems/palindrome-partitioning/description/)

回溯算法的思路是，对于每一个位置，我们尝试选择或者不选择，如果选择，那么判断是否为回文串，如果不是回文串，那么就直接剪枝。

```python
class Solution:
    def partition(self, s: str) -> List[List[str]]:
        n = len(s)
        ans = []
        cur = []
        def dfs(i):
            if i == n:
                ans.append(cur.copy())
                return
            for j in range(i,n):
                t = s[i:j+1]
                if t == t[::-1]: # 判断回文串
                    cur.append(t)
                    dfs(j+1)
                    cur.pop()
        dfs(0)
        return ans
```

### 解决组合问题

定义：从给定的元素中选取一定数量的元素，求出所有可能的组合。

组合问题的核心在于，每次选择时后面的元素不能再被重新选择，且**每个组合的顺序不影响结果**。这是区别于排列问题的最为关键的点。

练习题目1：[77. 组合](https://leetcode.cn/problems/combinations/description/)

这道题目就是最为经典的组合问题，我们需要在原有的子集问题基础上加多一个选择次数的限制，而利用这些限制，我们可以在原有的简单的搜索策略加上一些启发式的规则，统称为剪枝。

```python
class Solution:
    def combine(self, n: int, k: int) -> List[List[int]]:
        ans = []
        cur = []
        def dfs(i):
            if len(cur) == k:
                ans.append(cur.copy())
                return
            # 剪枝, [i,n] 还有 n-i+1个数字
            if n-i+1 < k-len(cur):
                return
            for j in range(i,n+1):
                cur.append(j)
                dfs(j+1)
                cur.pop()
        dfs(1)
        return ans
```

练习题目2：[216. 组合总和 III](https://leetcode.cn/problems/combination-sum-iii/description/)

这道题目和练习题目1十分类似，但是多出了一个限制，那就是最后选择的元素和要等于一个制定的数字，那么我们就可以将这个限制放在搜索的策略中，并且制定对应的剪枝方法，从而实现高效的搜索。

```python
class Solution:
    def combinationSum3(self, k: int, n: int) -> List[List[int]]:
        ans = []
        cur = []
        s = 0 # 当前和
        def dfs(i):
            nonlocal s
            # 剪枝1, [i,n], 个数限制
            if n-i+1 < k-len(cur):
                return
            # 剪枝2, i,i+1,i+2...n, 数字和限制
            if (n+i)*(n-i+1)//2 < n-s or s > n:
                return
            if len(cur)==k and s == n:
                ans.append(cur.copy())
                return
            for j in range(i,10):
                cur.append(j)
                s += j
                dfs(j+1)
                s -= j
                cur.pop()
        dfs(1)
        return ans
```

### 解决排列问题

定义：从给定的元素中选取一定数量的元素，使得元素间满足一定的顺序，求出所有可能的排列。

排列问题和组合问题的最大区别在于，排列问题需要考虑元素间的顺序，而组合问题只需要考虑元素是否被选择。

练习题目1：[46. 全排列](https://leetcode.cn/problems/permutations/description/)

```python
class Solution:
    def permute(self, nums: List[int]) -> List[List[int]]:
        n = len(nums)
        ans = []
        cur = []
        def dfs(s):
            if s == 0:
                ans.append(cur.copy())
                return
            for j in range(n):
                if s & (1<<j):
                    cur.append(nums[j])
                    dfs(s ^ (1<<j))
                    cur.pop()
        dfs((1<<n)-1)
        return ans
```

这里使用了二进制集合的方法表示了当前的选择的数字以及还没有选择的数字，比如数字`nums[i]`就对应了 $s$ 中的第 $i$ 位，0表示已经选择了，否则就表示还没有选择。

练习题目2：[51. N 皇后](https://leetcode.cn/problems/n-queens/description/)

此题的难点在于检查皇后是否处于同一行、同一列、同一对角线上。我们可以将对角线进行一个哈希编码，从而用于快速判断在某条对角线上是否存在皇后。

```python
class Solution:
    def solveNQueens(self, n: int) -> List[List[str]]:
        ans = []
        board = ["." * n for _ in range(n)]
        if n == 0:
            return ans
        column = [False] * n
        ldiag = [False] * (2 * n - 1)  # 左对角线
        rdiag = [False] * (2 * n - 1)  # 右对角线
        
        def backtrack(row):
            if row == n:
                ans.append(board.copy())
                return
            for col in range(n):
                # 计算左对角线和右对角线的索引
                l_diag_index = row - col + (n - 1)
                r_diag_index = row + col
                # 检查当前位置是否被攻击
                if column[col] or ldiag[l_diag_index] or rdiag[r_diag_index]:
                    continue
                # 放置皇后
                board[row] = board[row][:col] + 'Q' + board[row][col+1:]
                column[col] = ldiag[l_diag_index] = rdiag[r_diag_index] = True
                # 递归到下一行
                backtrack(row + 1)
                # 移除皇后（回溯）
                board[row] = board[row][:col] + '.' + board[row][col+1:]
                column[col] = ldiag[l_diag_index] = rdiag[r_diag_index] = False
        
        backtrack(0)
        return ans
```

## 动态规划经典问题

### 背包问题

背包问题是一类经典的可以使用动态规划解决的问题，它包含大量的变形，对于一般面试而言，只需要掌握其中的01背包和完全背包问题即可。

01背包问题和完全背包问题与以上的回溯算法思想非常类似，主要围绕着**选还是不选**做规划。对于动态规划的题目，一定要多加练习才能够掌握其中的精髓。

#### 01背包

##### 1. 问题描述

给定 $N$ 件物品和一个容量为 $V$ 的背包。第 $i$ 件物品的费用为 $C_i$ ，价值为 $W_i$ 。每种物品只能选择一次，问如何选择物品使得总价值最大，且总费用不超过背包容量。

##### 2. 动态规划求解
- **状态定义**: 设 $F[i][v]$ 表示前 $i$ 件物品放入容量为 $v$ 的背包时的最大价值。
- **状态转移方程**: 

  $$F[i][v] = \max(F[i-1][v], F[i-1][v-C_i] + W_i)$$

- **优化空间复杂度**: 可以使用一维数组 $F[v]$ ，并采用**逆序遍历**来避免覆盖问题。

##### 3. 基础Python代码模板

```python
def knapsack_01(weights, values, V):
    n = len(weights)
    dp = [0] * (V + 1)
    for i in range(n):
        for v in range(V, weights[i] - 1, -1):
            dp[v] = max(dp[v], dp[v - weights[i]] + values[i])
    return dp[V]

weights = [2, 3, 4, 5]
values = [3, 4, 5, 6]
V = 8
max_value = knapsack_01(weights, values, V)
print(f"01背包问题的最大价值为: {max_value}")
```

#### 完全背包问题

##### 1. 问题描述

与01背包不同，每种物品可以选择无限次。仍给定 $N$ 件物品和一个容量为 $V$ 的背包，求在总费用不超过背包容量的情况下，如何选择物品使得总价值最大。

##### 2. 动态规划求解
- **状态定义**: 设 $F[v]$ 表示容量为 $v$ 的背包可以获得的最大价值。
- **状态转移方程**:
  $$F[v] = \max(F[v], F[v - C_i] + W_i)$$
- **算法优化**: 采用顺序遍历更新 $F[v]$ ，以允许同一物品多次选择。

##### 3. 基础的Python代码模板

```python
def knapsack_complete(weights, values, V):
    n = len(weights)
    dp = [0] * (V + 1)
    for i in range(n):
        for v in range(weights[i], V + 1):
            dp[v] = max(dp[v], dp[v - weights[i]] + values[i])
    return dp[V]

weights = [2, 3, 4, 5]
values = [3, 4, 5, 6]
V = 8
max_value = knapsack_complete(weights, values, V)
print(f"完全背包问题的最大价值为: {max_value}")
```

#### 递推顺序的问题

可以发现一点，01背包和完全背包的实现代码十分类似，主要不同在于第二层循环的容量枚举顺序。在01背包中，枚举顺序是逆序的而在完全背包中则是顺序的。

为什么这样会可以呢？01背包限定了每一种物品选择的次数只能为1次，我们使用逆序的方法主要是为了首先更新大容量的dp值，保证了当前容量的dp值是仅仅依赖于前面的状态。

在完全背包中，每种物品可以被选取任意次，因此在更新 $F[v]$ 时，需要使用可能已经包含当前物品的状态。顺序遍历 $v$ 可以确保 $F[v - C_i]$ 已经包含了当前物品 $i$ 的选取情况。

更加具体的，如果我们按从 $C_i$ 到 $V$ 的顺序进行遍历，那么 $F[v]$ 的更新过程相当于在考虑“再选一次第 $i$ 种物品”的情况。这种更新方式允许我们在已经选取若干次当前物品的基础上，再次选取，从而得到正确的解。

#### 练习题目

1、[目标和](https://leetcode.cn/problems/target-sum/)

对于每一个数字我们可以选择使用它的正数或者是负数，形式上，我们可以假设将不同的数字放到两个堆里面，相当于是01选择。我们可以假设其中的正数和为 $sp$ ，然后其中的负数的绝对值和为 $sn$ ，那么就有：

$$
sp - sn = target
$$

由于 $sp + sn = s$ ， $s$ 是数组的和，就可以得到：

$$
\begin{align}
s - sn - sn &= target \\
s - target &= 2 * sn \\ 
\end{align}
$$

因此我们可以得到其中的 $sn = (s-target)/2$ ，这是一个固定的值，那么问题就转换为了从一堆数字中选取和恰好为 $sn$ 的方案数，这是一个经典的01背包题目。

参考代码：
```python
class Solution:
    def findTargetSumWays(self, nums: List[int], target: int) -> int:
        s = sum(nums) - target
        if s < 0 or s % 2 != 0:
            return 0
        sn = s // 2
        
        # 01 knapsack
        n = len(nums)
        dp = [0] * (sn + 1)
        dp[0] = 1 
        for i in range(n):
            for j in range(sn, nums[i]-1, -1):
                dp[j] += dp[j-nums[i]]
        
        return dp[sn]
```

2、[分割等和子集](https://leetcode.cn/problems/partition-equal-subset-sum/description/)

此题和上面的题目非常类似，读者可以自己体会。

参考代码：
```python
class Solution:
    def canPartition(self, nums: List[int]) -> bool:
        s = sum(nums)
        if s % 2 != 0:
            return False
        s //= 2
        n = len(nums)
        dp = [0] * (s + 1)
        dp[0] = 1
        for i in range(n):
            for j in range(s, nums[i]-1, -1):
                dp[j] |= dp[j-nums[i]]
                if j == s and dp[j]:
                    return True
        return False
```

这道题目中的dp值只包含了0或者1，所以可以使用bitset优化。对于位置 $j$ 而言， 每一次 $dp[j]$ 都是或上了前面的 $nums[i]$ 位置上的数字 $dp[j-nums[i]]$ 而已。

因此我们可以将整个数组看成是一个bitset去优化，并行计算所有的位置。

```python
class Solution:
    def canPartition(self, nums: List[int]) -> bool:
        total = sum(nums)
        if total % 2 != 1:
            target = total // 2
            dp = 1 
            for num in nums:
                dp |= dp << num  
            return (dp >> target) & 1 == 1  
        return False
```

3、[零钱兑换 I](https://leetcode.cn/problems/coin-change/description/)

本题就是最为经典的完全背包问题。

参考代码：
```python
inf = 0x3f3f3f3f

class Solution:
    def coinChange(self, coins: List[int], amount: int) -> int:
        dp = [inf] * (amount + 1)
        dp[0] = 0
        for c in coins:
            for v in range(c, amount+1):
                dp[v] = min(dp[v], dp[v-c]+1)
        return dp[amount] if dp[amount] < inf else -1
```

4、[零钱兑换 II](https://leetcode.cn/problems/coin-change-ii/description/)

这道题目和上题有所区别，这道题目更加关注的是不同的方案数量，但是也是属于完全背包的问题范畴，不过最优化目标函数变化了。

```python
class Solution:
    def change(self, amount: int, coins: List[int]) -> int:
        dp = [0] *  (amount + 1)
        dp[0] = 1
        for c in coins:
            for v in range(c, amount+1):
                dp[v] += dp[v-c]
        return dp[amount]
```
### 区间DP

区间DP是一种特殊的动态规划方法，主要用于解决一种区间子结构的线性DP问题，严格来说也属于下面的序列DP。其特点是：

1. 状态定义：通常定义 $dp[i][j]$ 表示闭区间 $[i,j]$ 上的最优解
2. 区间长度：一般从小区间逐渐扩展到大区间
3. 状态转移：通常需要在区间内枚举分割点 $k$

对于区间DP，有三种很常见的状态转移模式：

1. 合并模式： $dp[i][j] = \min/\max(dp[i][k] + dp[k+1][j]) + cost$
2. 首尾关联： $dp[i][j] = dp[i+1][j-1] + f(i,j)$
3. 区间扩展： $dp[i][j] = dp[i][j-1]$ 或 $dp[i+1][j] + f(i,j)$

其中， $f(i,j)$ 表示了我们需要自定义的处理或者代价函数。

#### 练习题目

1、[最长回文子串](https://leetcode.cn/problems/longest-palindromic-substring/description/)

给定一个字符串`s`，然后找到`s`中最长的回文子串是经典的区间动态规划题目。不妨定义 $dp[i][j]$ 表示字符串 $s[i:j]$ 是否为回文子串，那么这个转移方程就是常见的转移模式中的第二种：

$$\
dp[i][j] = dp[i+1][j-1]\ \text{and}\ s[i]==s[j]
$$

可以发现大区间的信息是由小区间决定的，所以在DP的时候需要按照从小区间到大区间的顺序递推。

```python
class Solution:
    def longestPalindrome(self, s: str) -> str:
        n = len(s)
        dp = [[False] * n for _ in range(n)]
        
        for i in range(n):
            dp[i][i] = True
            
        max_len = 1
        start = 0
        for length in range(2, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                if s[i] == s[j]:
                    dp[i][j] = dp[i+1][j-1] if length > 2 else True
                    if dp[i][j]:
                        max_len = length
                        start = i
        return s[start:start+max_len]
```

2、[最长回文子序列](https://leetcode.cn/problems/longest-palindromic-subsequence/)

除了以上谈到的最长回文子串问题，最长回文子序列问题也是区间DP的经典题目。不妨假设 $dp[i][j]$ 为子串 $s[i:j]$ 中的最长的回文子序列，那么可以发现转移方程属于第三种。对于两个端点的字符，如果是相等的，那就可以选择，如果不是，那么就不可能同时包含。

$$dp[i][j] = \max \left(dp[i+1][j], dp[i][j-1], dp[i+1][j-1]+2\ \text{if}\ s[i]==s[j]\right)$$

同样的大区间的信息是由小区间中的信息决定的，所以在DP的时候也是要从小区间开始枚举。

```python
class Solution:
    def longestPalindromeSubseq(self, s: str) -> int:
        n = len(s)
        dp = [[False] * n for _ in range(n)]
        
        for i in range(n):
            dp[i][i] = True
        
        ans = 1
        for length in range(2, n + 1):
            for i in range(n - length + 1):
                j = i + length - 1
                dp[i][j] = max(dp[i+1][j], dp[i][j-1])
                if s[i] == s[j]:
                    if length == 2:
                        dp[i][j] = 2
                    else:
                        dp[i][j] = max(dp[i][j], dp[i+1][j-1]+2)
                ans = max(ans, dp[i][j])
        return ans
```

### 序列DP

序列DP一般涉及到数组的子序列和子数组结构，一般来说子数组问题会相对比较简单，具有单调性质的前提下还可以考虑滑动窗口算法，但是子序列结构不像子串结构那样具有相邻的良好性质——当前状态通常依赖于相邻元素的最优状态，对于子序列来说，当前的最优状态通常来自于前面区间所有可能的最优状态。因此，**子序列DP通常可以使用高级数据结构来维护区间状态，从而加速转移**，常见的有树状数组和线段树以及有序表，但是面试通常不会涉及到这类编码复杂的情况，所以稍作了解即可，下面的问题也不会涉及到此类解法。

**序列DP在面试或者笔试中十分常见**，建议熟练掌握。

#### 练习题目

简单的序列DP有一些常见的状态设计：

- $dp[i]$ 表示以第 $i$ 个元素结尾的最优决策。
- $dp[i]$ 表示前 $i$ 个元素的最优决策。

1、[最长递增子序列](https://leetcode.cn/problems/longest-increasing-subsequence/description/)

给定一个数组`nums`，找到其中的最长的严格递增子序列的长度。这是一个经典的序列DP问题，不妨假设 $dp[i]$ 表示以第 $i$ 个元素结尾的最长严格递增子序列的长度，那么就可以得到转移方程：

$$
dp[i] = \max \left(dp[j]+1\right)\text{if}\ j < i\ \text{and}\ nums[j]<nums[i]
$$

```python
class Solution:
    def lengthOfLIS(self, nums: List[int]) -> int:
        n = len(nums)
        dp = [0] * n
        ans = 0
        for i in range(n):
            for j in range(i):
                if dp[j] > dp[i] and nums[j] < nums[i]:
                    dp[i] = dp[j]
            dp[i] += 1
            ans = max(ans, dp[i])
        return ans
```

2、[最长公共子序列](https://leetcode.cn/problems/longest-common-subsequence/description/)

给定两个字符串`text1` 和`text2`，返回这两个字符串的最长公共子序列的长度。如果不存在公共子序列，返回0。这道题目相比前面的序列DP的题目有一个最大不同点是它需要在两个字符串上进行决策，因此状态里面应该也要多一个维度。不妨设 $dp[i][j]$ 表示`text1`前 $i$ 个字符和`text2`前 $j$ 个字符所能找到的最长公共子序列的长度，那么我们可以对尾端的两个字符做决策，要么匹配成对，要么只能选择其一。

$$
dp[i][j] = \max \left(dp[i][j-1],dp[i-1][j],dp[i-1][j-1]+1\ \text{if}\ text1[i]==text2[j]\right)
$$

```python
class Solution:
    def longestCommonSubsequence(self, text1: str, text2: str) -> int:
        n, m = len(text1), len(text2)
        dp = [[0]*(m+1) for _ in range(n+1)]
        for i in range(1,n+1):
            for j in range(1,m+1):
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
                if text1[i-1] == text2[j-1]:
                    dp[i][j] = max(dp[i][j], dp[i-1][j-1]+1)
        return dp[n][m]
```

3、[最大子数组和](https://leetcode.cn/problems/maximum-subarray/description/)

如果数组全部由正数构成，那么子数组的和就有单调性质，具体来说同一个元素结尾的子数组，长度越长，子数组的和肯定越大，可以使用滑动窗口的算法解决。但是如果数组里面的元素存在负数，那么就不能这么做了，这个时候只能使用DP解决。不妨假设 $dp[i]$ 表示以第 $i$ 个元素结尾的最大子数组和，那么就有：

$$
dp[i] = \max \left(dp[i-1], 0\right) + a[i]
$$

观察转移方程，本质上完全可以使用两个变量维护而无需DP数组。

```python
class Solution:
    def maxSubArray(self, nums: List[int]) -> int:
        ans = nums[0]
        a = nums[0]
        for i in range(1,len(nums)):
            b = a+nums[i] if a > 0 else nums[i]
            if b > ans:
                ans = b
            a = b
        return ans
```

4、[编辑距离](https://leetcode.cn/problems/edit-distance/description/)

给定两个单词`word1`和`word2`，请返回将`word1`转换成`word2`所使用的最少操作数。

每一次可以对一个单词进行如下三种操作：

- 插入一个字符
- 删除一个字符
- 替换一个字符

这道题目也是一道十分经典的序列DP问题，涉及到了在两个字符串上进行动态规划。采用上面的求解最长公共子序列的思路，不妨设 $dp[i][j]$ 表示让`word1`前 $i$ 个字符和`word2`前 $j$ 个字符的编辑距离。思考这三种操作带来的影响，首先可以手动模拟一下整个过程，不难发现，插入和删除是相对等价的，假设`word1`转换到`word2`中的某一步使用了插入操作，同样可以在对应的`word2`中删除该字符，都是一样的代价。所以对于字符串尾端的两个字符，本质上总共就有三种选择，要么`word1`前 $i$ 个字符后面插入一个字符匹配了`word2`的第 $j$ 个字符，要么`word2`前 $j$ 个字符后面插入一个字符匹配了`word1`的第 $i$ 个字符，要么`word1`中的第 $i$ 个字符和`word2`中的第 $j$ 个字符匹配，如果不相同就做修改操作。

$$
dp[i][j] = \min \left(dp[i-1][j]+1,dp[i][j-1]+1,dp[i-1][j-1]+(word1[i]\ne word2[j])\right)
$$

```python
class Solution:
    def minDistance(self, word1: str, word2: str) -> int:
        n, m = len(word1), len(word2)
        dp = [[0x3f3f3f3f] * (m+1) for _ in range(n+1)]
        for i in range(n+1):
            dp[i][0] = i
        for i in range(m+1):
            dp[0][i] = i
        for i in range(1, n+1):
            for j in range(1, m+1):
                dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1)
                cost = 1 if word1[i-1] != word2[j-1] else 0
                dp[i][j] = min(dp[i][j], dp[i-1][j-1]+cost)
        return dp[n][m]
```

### 计数DP

计数类型的动态规划问题也是十分常见的一种类型，其中主要也是以线性DP为主，比较难的是数位DP，下面会分别通过练习题进行对应的讲解。

#### 练习题目

1、[爬楼梯](https://leetcode.cn/problems/climbing-stairs/description/)

假设有人正在爬楼梯。需要 $n$ 阶才能到达楼顶。每次可以爬 $1$ 或 $2$ 个台阶。有多少种不同的方法可以爬到楼顶呢？

爬楼梯是一种最为简单的计数DP问题。不妨假设 $dp[i]$ 为到达第 $i$ 个台阶的方法数，那么很容易可以得到转移方程：

$$
dp[i] = dp[i-1] + dp[i-2]
$$

从这个状态转移方程来看，其实本质上我们所求解的是斐波那契数，因此我们只需要两个变量即可。

```python
class Solution:
    def climbStairs(self, n: int) -> int:
        if n <= 1:
            return 1
        a, b = 1, 1
        for i in range(1,n):
            c = a + b
            a = b
            b = c
        return b
```

2、[不同路径](https://leetcode.cn/problems/unique-paths/description/)

在一个网格图中，每一步只能往右边走或者往下面走，从左上角出发到达右下角有多少中不同的走路方法？这是一个非常经典的网格计数DP问题。

在网格图中，我们经常会使用二维的DP数组来表示状态。不妨假设 $dp[i][j]$ 表示从左上角出发到达点 $(i,j)$的方法数量。那么就很容易得到状态转移方程：

$$
dp[i][j] = dp[i-1][j] + dp[i][j-1]
$$

```python
class Solution:
    def uniquePaths(self, m: int, n: int) -> int:
        dp = [[0] * (n+1) for _ in range(m+1)]
        dp[1][1] = 1
        for i in range(1,m+1):
            for j in range(1,n+1):
                dp[i][j] += dp[i-1][j] + dp[i][j-1]
        return dp[m][n]
```

3、[数字1的个数](https://leetcode.cn/problems/number-of-digit-one/description/)

给定一个整数 $n$ ，计算所有小于等于 $n$ 的非负整数中数字 $1$ 出现的个数。

这道题目属于比较复杂的计数DP类型，也称数位DP。这种类型的题目一般来说都具备类似的套路，且通常形式为求解在一个具体的限制区间中的满足某种性质的数字的个数。
这种性质通常来说和数位有关系。比如上题，我们需要求解所有数字中的1出现的具体的次数，这就是很经典的数位DP的出现形式。

通常我们使用记忆化搜索实现数位DP的动态规划求解而不是使用递推的方法，因为记忆化搜索非常灵活，相对来说，递推实现难度较大。
在记忆化搜索的时候，我们脑海中应该想象着填数字的过程，而且通常来说我们需要关注以下的一些变量：

- `is_num` ，表示当前位置下，前面是否已经填了任何一个大于0的数字。（因为不能包含前导零）
- `is_limit` ，表示当前位置下，能够填的数字是9还是对应的一个上限。

```python
class Solution:
    def countDigitOne(self, n: int) -> int:
        s = str(n)

        # 使用cache装饰器非常方便实现记忆化搜索
        @cache
        def dfs(p, is_limit, is_num, cnt) -> int:
            # p表示当前填数字的位置，cnt表示目前填了多少个1
            if p == len(s):
                return cnt
            up = int(s[p]) if is_limit else 9
            res = 0
            if not is_num:
                res += dfs(p+1, False, False, cnt) # 依然选择不填
                # 这里必须要从1开始选择，否则就是包含前导0
                for i in range(1,up+1):
                    res += dfs(p+1, is_limit and i == up, True, cnt + (i == 1))
            else:
                for i in range(0, up+1):
                    res += dfs(p+1, is_limit and i == up, True, cnt + (i == 1))
            return res
        
        return dfs(0, True, False, 0)
```

## 基础数据结构经典问题（链表、队列、栈）

### 栈
栈是一种后进先出(LIFO)的数据结构，只能在一端(栈顶)进行操作。主要操作包括：

- `push`: 将元素添加到栈顶
- `pop`: 移除栈顶元素
- `peek/top`: 查看栈顶元素但不移除

栈在递归、表达式求值、括号匹配等场景中应用广泛，而且属于面试中经常考察的内容，对思考的要求偏高，需要深刻理解掌握经典的问题以及变式问题。下面主要介绍栈的经典运用题目和单调栈的应用题目。

1、[有效的括号](https://leetcode.cn/problems/valid-parentheses/description)

这是一道十分经典的栈的运用题目，但是思维很深刻。建模上，我们将左括号看作是进栈，右括号看作是出栈，那么理论上所有的合法的有效括号序列都可以唯一对应一个出进栈的操作序列。

```python
class Solution:
    def isValid(self, s: str) -> bool:
        dic = {'{': '}',  '[': ']', '(': ')', '?': '?'}
        stack = ['?']
        for c in s:
            if c in dic: 
                stack.append(c)
            elif dic[stack.pop()] != c: 
                return False 
        return len(stack) == 1
```

在Python语言中没有像java, cpp这些语言拥有内置的栈的数据结构，但是我们可以使用一个列表来模拟栈的行为，由于栈每一次都是操作最后面的一个元素，所以性能上可以得到保证。

2、[最长有效括号](https://leetcode.cn/problems/longest-valid-parentheses/description)

此题是上题的强化版本，思维难度高了很多。简单来讲，此题需要在不合法的括号序列中找到最长的合法的括号子串，也就意味着找到的合法子串一定也可以唯一对应一个栈的操作序列，由于我们需要找到的是子串，这说明所有合法的括号子串在原来的括号序列中是一段一段的形式。

比方说我们有这个字符串：`(()())))()()(()))((())`，可以看到其中的合法括号子串有：

- `(()())`
- `()()(())`
- `(())`

从上面的结果来看，我们首先可以使用一个栈将所有的合法的括号位置标记出来，然后在从左到右遍历即可。

```python
class Solution:
    def longestValidParentheses(self, s: str) -> int:
        stack = []
        valid = [False] * len(s)
        
        # 标记有效的括号对
        for i in range(len(s)):
            if s[i] == '(':
                stack.append(i)
            else:  # ')'
                if stack and s[stack[-1]] == '(':
                    valid[stack[-1]] = True
                    valid[i] = True
                    stack.pop()
        
        # 计算最长连续有效括号的长度
        max_len = 0
        current_len = 0
        
        for i in range(len(s)):
            if valid[i]:
                current_len += 1
            else:
                max_len = max(max_len, current_len)
                current_len = 0
        
        # 不要忘记检查最后一组连续有效括号
        max_len = max(max_len, current_len)
        return max_len
```

## 字符串经典问题

## 基础图论问题

## 基础计算几何问题

## 插入排序

插入排序是一种**简单直观、稳定性强**的排序算法，核心思想源于日常生活中整理扑克牌的行为——每次拿起一张牌，插入到手中已整理好的牌组的合适位置，最终得到有序序列。它适用于小规模数据排序，时间复杂度为O(n²)，空间复杂度为O(1)，属于**原地排序**（无需额外开辟大量空间）和**稳定排序**（相等元素相对位置不变），是入门排序算法的绝佳选择。

### 插入排序核心原理
插入排序的核心逻辑是将数组划分为「有序区间」和「无序区间」，通过逐步扩大有序区间实现整体排序，具体步骤可拆解为3步：

1.  初始化区间：将数组的**第一个元素**视为初始有序区间（只有一个元素，天然有序），剩余元素构成无序区间。
2.  逐个插入元素：从无序区间的第一个元素开始（记为`key`），将其与有序区间的元素**从后向前逐一比较**。
3.  调整有序区间：若有序区间的元素大于`key`（升序逻辑），则将该元素向后移动一位，腾出插入位置；直到找到小于或等于`key`的元素，将`key`插入到该元素的后方，此时有序区间长度+1。

重复步骤2-3，直到无序区间为空，整个数组即为有序序列。

### 举个直观例子（升序排序）
假设待排序数组为 `[41, 67, 34, 0, 69, 24]`，排序过程如下：
- 初始状态：有序区间 `[41]`，无序区间 `[67, 34, 0, 69, 24]`
- 插入67：67>41，直接插入有序区间末尾 → 有序区间 `[41, 67]`
- 插入34：34<67（67后移），34<41（41后移），插入最前方 → 有序区间 `[34, 41, 67]`
- 插入0：0<67（后移）、0<41（后移）、0<34（后移），插入最前方 → 有序区间 `[0, 34, 41, 67]`
- 插入69：69>67，插入末尾 → 有序区间 `[0, 34, 41, 67, 69]`
- 插入24：24<69（后移）、24<67（后移）、24<41（后移）、24>34（停止），插入34后方 → 最终有序数组 `[0, 24, 34, 41, 67, 69]`

### 插入排序伪代码（升序）
伪代码不依赖具体编程语言，仅描述核心逻辑，清晰易懂，便于转化为任意语言代码：

```plaintext
// 输入：待排序数组 arr，数组长度 n
// 输出：有序数组 arr（升序）
function insertionSort(arr, n):
    // 从第2个元素开始（索引1），遍历无序区间
    for i from 1 to n-1:
        key = arr[i]  // 当前要插入的元素（无序区间首个元素）
        j = i - 1     // 有序区间的最后一个元素索引
        
        // 从后向前遍历有序区间，移动大于key的元素
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]  // 元素后移，腾出位置
            j = j - 1            // 继续向前比较
        
        arr[j + 1] = key  // 将key插入到正确位置
    return arr
```

#### 伪代码关键说明
- 循环范围：`i` 从1开始（跳过初始有序的第一个元素），到`n-1`结束（覆盖所有无序元素）。
- 终止条件：`while`循环有两个终止条件——要么遍历完有序区间（`j < 0`），要么找到小于等于`key`的元素（`arr[j] <= key`）。
- 插入位置：循环结束后，`j+1`就是`key`的最终位置（因为`j`停在小于等于`key`的元素索引，或-1）。

### C++实现插入排序（升序）
C++实现采用`vector`存储数组（适配动态长度），包含「排序函数」「打印函数」和「测试逻辑」，兼顾可读性和实用性，支持随机数组测试：

```cpp
#include <iostream>
#include <vector>
#include <cstdlib>  // 生成随机数
#include <ctime>    // 设置随机数种子

// 插入排序函数（升序，原地排序）
void insertionSort(std::vector<int>& arr) {
    int n = arr.size();
    // 遍历无序区间（从索引1开始）
    for (int i = 1; i < n; ++i) {
        int key = arr[i];  // 当前要插入的元素
        int j = i - 1;     // 有序区间末尾索引
        
        // 移动有序区间中大于key的元素
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;  // 插入key到正确位置
    }
}

// 打印数组（辅助函数）
void printArray(const std::vector<int>& arr) {
    for (int num : arr) {
        std::cout << num << " ";
    }
    std::cout << std::endl;
}

int main() {
    // 1. 生成随机测试数组（10个元素，范围0-99）
    srand(time(0));  // 随机数种子，确保每次运行结果不同
    std::vector<int> arr(10);
    for (int i = 0; i < 10; ++i) {
        arr[i] = rand() % 100;
    }

    // 2. 输出排序前后的数组
    std::cout << "排序前：";
    printArray(arr);
    
    insertionSort(arr);  // 执行插入排序
    
    std::cout << "排序后：";
    printArray(arr);

    return 0;
}
```

#### 运行示例
```
排序前：41 67 34 0 69 24 78 58 62 64 
排序后：0 24 34 41 58 62 64 67 69 78 
```

#### C++实现特点
- 原地排序：仅使用常数级额外空间（`key`和`j`两个变量），空间效率高。
- 适配动态数组：用`vector`代替固定数组，支持任意长度的数组排序。
- 兼容性强：只需修改`while`循环中的`arr[j] > key`为`arr[j] < key`，即可改为降序排序。

### Python实现插入排序（升序）
Python实现更简洁，利用列表的特性简化逻辑，同样包含测试代码，适合快速验证和学习：

```python
def insertion_sort(arr):
    n = len(arr)
    # 遍历无序区间（从索引1开始）
    for i in range(1, n):
        key = arr[i]  # 当前要插入的元素
        j = i - 1     # 有序区间末尾索引
        
        # 移动有序区间中大于key的元素
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        
        arr[j + 1] = key  # 插入key到正确位置
    return arr

# 测试代码
if __name__ == "__main__":
    # 随机生成测试数组（10个元素，范围0-99）
    import random
    arr = [random.randint(0, 99) for _ in range(10)]
    
    print("排序前：", arr)
    insertion_sort(arr)
    print("排序后：", arr)
```

#### 运行示例
```
排序前： [41, 67, 34, 0, 69, 24, 78, 58, 62, 64]
排序后： [0, 24, 34, 41, 58, 62, 64, 67, 69, 78]
```

#### Python实现特点
- 语法简洁：用`range`函数简化循环，无需手动计算数组长度（`len(arr)`直接获取）。
- 原地修改：直接对输入列表进行修改，无需返回新列表（返回值仅为方便链式调用）。
- 通用性强：支持整数、浮点数等可比较类型的列表排序，例如`[3.14, 1.2, 5.6]`也可正常排序。

### 插入排序的优缺点与适用场景
#### 优点
1.  稳定性强：相等元素的相对位置不会改变（例如`[2, 1, 2]`排序后仍为`[1, 2, 2]`）。
2.  空间效率高：原地排序，空间复杂度O(1)，无需额外开辟数组。
3.  适应性好：若数组已接近有序，时间复杂度可降至O(n)（只需少量比较，无需大量移动元素）。
4.  实现简单：代码量少，逻辑直观，适合入门学习和小规模数据处理。

#### 缺点
- 时间复杂度较高：最坏情况（完全逆序）和平均情况均为O(n²)，不适合大规模数据（如n>10000）。
- 元素移动次数多：每次插入都可能需要移动有序区间的多个元素，效率低于冒泡排序和选择排序（同等n下）。

#### 适用场景
- 小规模数据排序（n≤1000），例如表单局部排序、手动输入数据排序。
- 已接近有序的数组优化，例如数据库查询结果的二次排序。
- 嵌入式系统或内存受限场景（空间复杂度O(1)的优势）。

### 插入排序时间复杂度O(n²)的计算逻辑（通俗拆解）
插入排序的时间复杂度由「比较操作」和「元素移动操作」共同决定，核心是**两层嵌套循环的执行次数**——外层循环遍历所有元素，内层循环在最坏/平均情况下遍历有序区间，两者乘积即为O(n²)，具体计算过程如下：

#### 先明确两个前提
1.  时间复杂度分析的是「最坏情况」（最耗时场景）或「平均情况」，插入排序的最坏情况是**数组完全逆序**（每次插入都要移动有序区间的所有元素）。
2.  时间复杂度只关注「最高次项」，忽略常数项和低次项（比如n²+2n+3，最终简化为O(n²)）。

#### 分步计算（以长度为n的数组为例）
1. 外层循环：遍历无序区间（执行n-1次）
插入排序的外层循环从索引1开始（第1个元素是初始有序区间），到索引n-1结束，共执行 **n-1次**（对应n-1个无序元素，每个元素都要插入一次）。

2. 内层循环：比较+移动元素（最坏情况执行次数累加）
内层循环的执行次数，取决于当前要插入的元素（key）在有序区间中的位置——最坏情况下（逆序数组），每次插入的key都是当前有序区间的最小值，需要**从有序区间末尾遍历到最开头**，执行次数等于当前有序区间的长度：
- 第1次插入（i=1）：有序区间长度=1 → 内层循环执行1次
- 第2次插入（i=2）：有序区间长度=2 → 内层循环执行2次
- 第3次插入（i=3）：有序区间长度=3 → 内层循环执行3次
- ...
- 第n-1次插入（i=n-1）：有序区间长度=n-1 → 内层循环执行n-1次

3. 总执行次数（最坏情况）
内层循环的总执行次数是一个等差数列求和：  
1 + 2 + 3 + ... + (n-1) = **n(n-1)/2**

展开后为：(n² - n)/2，即 0.5n² - 0.5n。

4. 简化为O(n²)
根据时间复杂度的「大O记法规则」：
- 只保留最高次项（此处为0.5n²）
- 忽略最高次项的系数（0.5可省略）

最终插入排序的**最坏时间复杂度和平均时间复杂度均为O(n²)** （平均情况是最坏情况的一半，仍为n²量级）。

#### 通俗类比（帮你快速记住）
相当于排队整理队伍，n个人从第2个人开始，每人都要从后往前找到自己的位置：
- 第2个人最多看1个人的位置
- 第3个人最多看2个人的位置
- ...
- 第n个人最多看n-1个人的位置

所有人找位置的总次数，就是1+2+...+(n-1)，差不多是n²的一半，所以时间复杂度是O(n²)。

需要我用具体的逆序数组（比如[5,4,3,2,1]），一步步演示每轮循环的执行次数，帮你更直观理解吗？

### 总结
插入排序的核心是「逐步插入、扩大有序区间」，逻辑源于生活，实现简单易懂，是排序算法的入门必备知识点。本文通过「原理拆解→伪代码→双语言实现」的流程，帮大家从理解到落地掌握插入排序，无论是C++的严谨性还是Python的简洁性，都能覆盖不同学习场景的需求。

## AIGC 算法岗通用面试题

## 目录

- [1. 大模型算法岗实习面经 攒人品](#batch2-p1)
  - [1. multi-head attention](#batch2-p1-q1)
  - [2. 1D RoPE](#batch2-p1-q2)
  - [3. 前向传播反向传播numpy推导实现](#batch2-p1-q3)
  - [4. KL_divergence手撕](#batch2-p1-q4)
  - [5. 损失函数手撕](#batch2-p1-q5)
  - [6. 梯度下降法求解某个给定函数的极值点](#batch2-p1-q6)
  - [7. Causal Conv（在VideoVAE中最主流的技术，包括3DConv和2+1D Conv）](#batch2-p1-q7)
  - [8. 手撕Diffusion](#batch2-p1-q8)

<a id="batch2-p1"></a>
### 1. 大模型算法岗实习面经 攒人品

#### 面试问题汇总

<a id="batch2-p1-q1"></a>
##### 1. multi-head attention

**回答：**
Transformer 的核心是 self-attention：通过 Q/K/V 计算 token 间相关性，softmax 后聚合 V；多头注意力让不同子空间学习不同关系，FFN 提供非线性表达，残差和归一化保证深层训练稳定。MHA 实现时要关注维度变换、mask 广播、除以 sqrt(d_k) 防止 softmax 饱和，以及推理阶段 KV cache 的复用。

<a id="batch2-p1-q2"></a>
##### 2. 1D RoPE

**回答：**
这类问题要先回答核心定义，再讲为什么需要它、如何实现、适用边界和工程风险。面试中不要只背概念，要结合大模型算法岗常见场景：数据构建、训练稳定性、推理成本、评估体系、线上鲁棒性和业务指标，给出可落地的判断。

<a id="batch2-p1-q3"></a>
##### 3. 前向传播反向传播numpy推导实现

**回答：**
这类问题要先回答核心定义，再讲为什么需要它、如何实现、适用边界和工程风险。面试中不要只背概念，要结合大模型算法岗常见场景：数据构建、训练稳定性、推理成本、评估体系、线上鲁棒性和业务指标，给出可落地的判断。

<a id="batch2-p1-q4"></a>
##### 4. KL_divergence手撕

**回答：**
KL 散度衡量两个概率分布差异。在 RLHF/PPO/GRPO 中，它常用于约束当前策略不要偏离 reference/SFT 模型太远，防止模型为了追求 reward 出现语言退化、过度模板化或 reward hacking。交叉熵 H(P,Q)=H(P)+KL(P||Q)，当真实分布 P 固定时，最小化交叉熵等价于最小化 KL。

<a id="batch2-p1-q5"></a>
##### 5. 损失函数手撕

**回答：**
手撕题要先明确输入输出和复杂度，再写稳健实现。链表题注意 dummy/head、空指针和边界；第 K 大可用大小为 K 的最小堆或 quickselect；shuffle 要用 Fisher-Yates，保证每个排列等概率；k-means 要说明初始化、分配、更新、收敛条件和空簇处理。面试中代码可简洁，但复杂度、边界和测试样例必须讲清楚。

<a id="batch2-p1-q6"></a>
##### 6. 梯度下降法求解某个给定函数的极值点

**回答：**
这类问题要先回答核心定义，再讲为什么需要它、如何实现、适用边界和工程风险。面试中不要只背概念，要结合大模型算法岗常见场景：数据构建、训练稳定性、推理成本、评估体系、线上鲁棒性和业务指标，给出可落地的判断。

<a id="batch2-p1-q7"></a>
##### 7. Causal Conv（在VideoVAE中最主流的技术，包括3DConv和2+1D Conv）

**回答：**
这类问题要先回答核心定义，再讲为什么需要它、如何实现、适用边界和工程风险。面试中不要只背概念，要结合大模型算法岗常见场景：数据构建、训练稳定性、推理成本、评估体系、线上鲁棒性和业务指标，给出可落地的判断。

<a id="batch2-p1-q8"></a>
##### 8. 手撕Diffusion

**回答：**
底层训练/推理问题要从通信、算子、显存和调度定位。NCCL timeout 常见原因包括某卡 OOM/异常退出、通信拓扑或网络问题、不同 rank 执行路径不一致、数据加载卡住。Kernel fusion 的收益来自减少显存读写和 launch overhead，但如果寄存器压力、occupancy、访存模式或并行粒度变差，性能反而下降。MoE 要看专家负载均衡、路由熵、专家专门化和通信开销。


---

<a id="general-java-agent-20261128-956136694514778112"></a>
## 2026-11-28 Java后端与Agent开发50道高频面试题详解

## 目录

- [2026-11-28 Java后端与Agent开发50道高频面试题详解](#general-java-agent-20261128-956136694514778112)
  - [一、Java基础与并发](#general-java-agent-20261128-956136694514778112-s01)
    - [1. ==、equals 和 hashCode 之间的关系是什么？](#general-java-agent-20261128-956136694514778112-q01)
    - [2. Java 常见集合有哪些？如何根据业务场景进行选型？](#general-java-agent-20261128-956136694514778112-q02)
    - [3. HashMap 的底层原理、扩容机制及哈希冲突解决方式是什么？](#general-java-agent-20261128-956136694514778112-q03)
    - [4. ConcurrentHashMap 如何保证线程安全？](#general-java-agent-20261128-956136694514778112-q04)
    - [5. 进程和线程有什么区别？线程上下文切换有什么开销？](#general-java-agent-20261128-956136694514778112-q05)
    - [6. 如何理解原子性、可见性和有序性？Java 内存模型（JMM）是什么？](#general-java-agent-20261128-956136694514778112-q06)
    - [7. synchronized、volatile、ReentrantLock、CAS、AQS 的原理及区别是什么？](#general-java-agent-20261128-956136694514778112-q07)
    - [8. 线程池的核心参数、执行流程及拒绝策略是什么？实际开发中如何设置线程池参数？](#general-java-agent-20261128-956136694514778112-q08)
  - [二、JVM](#general-java-agent-20261128-956136694514778112-s02)
    - [1. JVM 的内存结构是什么？Java 对象的生命周期是怎样的？](#general-java-agent-20261128-956136694514778112-q09)
    - [2. JVM 如何判断对象是否可以回收？常见垃圾回收算法及垃圾收集器有哪些？](#general-java-agent-20261128-956136694514778112-q10)
    - [3. 线上出现 CPU 飙升、OOM、频繁 Full GC，应该如何排查？](#general-java-agent-20261128-956136694514778112-q11)
  - [三、MySQL](#general-java-agent-20261128-956136694514778112-s03)
    - [1. MySQL 为什么使用 B+ 树作为索引结构？聚簇索引、非聚簇索引、回表、覆盖索引分别是什么？](#general-java-agent-20261128-956136694514778112-q12)
    - [2. 联合索引的最左前缀原则是什么？哪些情况可能导致索引失效？](#general-java-agent-20261128-956136694514778112-q13)
    - [3. 如何排查和优化慢 SQL？EXPLAIN 重点关注哪些字段？](#general-java-agent-20261128-956136694514778112-q14)
    - [4. MySQL 如何保证事务的 ACID 特性？Undo Log、Redo Log、Binlog 分别有什么作用？](#general-java-agent-20261128-956136694514778112-q15)
    - [5. MySQL 的事务隔离级别有哪些？MVCC 的实现原理是什么？](#general-java-agent-20261128-956136694514778112-q16)
    - [6. 快照读和当前读有什么区别？MySQL 如何解决幻读问题？如何排查死锁？](#general-java-agent-20261128-956136694514778112-q17)
  - [四、Redis](#general-java-agent-20261128-956136694514778112-s04)
    - [1. Redis 为什么快？常见数据结构及其应用场景有哪些？](#general-java-agent-20261128-956136694514778112-q18)
    - [2. Redis 的过期删除、内存淘汰和持久化机制是什么？](#general-java-agent-20261128-956136694514778112-q19)
    - [3. 什么是缓存穿透、缓存击穿和缓存雪崩？如何解决？](#general-java-agent-20261128-956136694514778112-q20)
    - [4. 如何保证 Redis 与 MySQL 的数据一致性？](#general-java-agent-20261128-956136694514778112-q21)
    - [5. 如何使用 Redis 实现分布式锁？如何解决锁过期、误删、续期及主从切换问题？](#general-java-agent-20261128-956136694514778112-q22)
  - [五、消息队列与分布式系统](#general-java-agent-20261128-956136694514778112-s05)
    - [1. 为什么使用消息队列？Kafka 为什么具有较高的吞吐量？如何进行消息队列选型？](#general-java-agent-20261128-956136694514778112-q23)
    - [2. 如何解决消息丢失、重复消费、顺序消费和消息堆积问题？](#general-java-agent-20261128-956136694514778112-q24)
    - [3. 如何保证接口和业务操作的幂等性？](#general-java-agent-20261128-956136694514778112-q25)
    - [4. 如何保证分布式场景下的数据一致性？如何理解最终一致性？](#general-java-agent-20261128-956136694514778112-q26)
    - [5. 如何设计一个高并发、高可用系统？如何实现限流、熔断、降级和资源隔离？](#general-java-agent-20261128-956136694514778112-q27)
  - [六、Spring、计算机网络与安全](#general-java-agent-20261128-956136694514778112-s06)
    - [1. Spring 的 IOC 和 AOP 原理是什么？事务传播机制有哪些？哪些情况下事务会失效？](#general-java-agent-20261128-956136694514778112-q28)
    - [2. TCP 如何保证可靠传输？为什么需要三次握手？HTTP、HTTPS 及不同 HTTP 版本有什么区别？](#general-java-agent-20261128-956136694514778112-q29)
    - [3. 如何设计一套安全的认证与授权系统？Session、JWT、RBAC 分别解决什么问题？](#general-java-agent-20261128-956136694514778112-q30)
  - [七、Agent核心原理](#general-java-agent-20261128-956136694514778112-s07)
    - [1. LLM 和 Agent 有什么区别？Agent 的核心组成有哪些？](#general-java-agent-20261128-956136694514778112-q31)
    - [2. Agent Loop 的完整执行流程是什么？如何设计终止条件，避免无限循环？](#general-java-agent-20261128-956136694514778112-q32)
    - [3. Function Calling、MCP、Skill、CLI 分别是什么？它们之间有什么区别和联系？](#general-java-agent-20261128-956136694514778112-q33)
    - [4. 什么是 Agent Harness？它主要解决哪些问题？](#general-java-agent-20261128-956136694514778112-q34)
    - [5. Workflow 和自主 Agent 有什么区别？实际开发中如何选型？](#general-java-agent-20261128-956136694514778112-q35)
    - [6. 单 Agent 和多 Agent 有什么区别？什么场景下真正需要多 Agent 协作？](#general-java-agent-20261128-956136694514778112-q36)
  - [八、上下文工程与记忆](#general-java-agent-20261128-956136694514778112-s08)
    - [1. Prompt Engineering 和 Context Engineering 有什么区别？如何组织高质量的上下文？](#general-java-agent-20261128-956136694514778112-q37)
    - [2. 如何设计 Agent 的短期记忆和长期记忆？如何进行记忆提取、存储、检索和更新？](#general-java-agent-20261128-956136694514778112-q38)
    - [3. 在上下文窗口有限的情况下，如何处理长对话和长周期任务？如何避免上下文污染和关键信息丢失？](#general-java-agent-20261128-956136694514778112-q39)
  - [九、RAG与大模型](#general-java-agent-20261128-956136694514778112-s09)
    - [1. 大模型为什么会产生幻觉？如何从工程层面减少幻觉？](#general-java-agent-20261128-956136694514778112-q40)
    - [2. RAG 的完整执行流程是什么？文档切分、Embedding、向量检索和 Rerank 分别起什么作用？](#general-java-agent-20261128-956136694514778112-q41)
    - [3. RAG 的回答效果不好，如何定位问题？如何优化召回率和回答准确率？](#general-java-agent-20261128-956136694514778112-q42)
  - [十、Agent工程化与可靠性](#general-java-agent-20261128-956136694514778112-s10)
    - [1. 如何保证 Agent 工具调用的准确性与可靠性？如果模型生成错误参数应该如何处理？](#general-java-agent-20261128-956136694514778112-q43)
    - [2. 如何保证 Agent 的安全性？如何防御 Prompt Injection、越权操作和敏感信息泄露？](#general-java-agent-20261128-956136694514778112-q44)
    - [3. Agent 执行长周期任务时，如何实现状态管理、任务中断、断点恢复和失败重试？](#general-java-agent-20261128-956136694514778112-q45)
    - [4. 如何处理 Agent 的高并发请求、模型超时、服务不可用及 Token 成本问题？](#general-java-agent-20261128-956136694514778112-q46)
    - [5. SSE 和 WebSocket 有什么区别？如何实现可靠的流式输出、断线重连和请求取消？](#general-java-agent-20261128-956136694514778112-q47)
    - [6. 如何建立一套 Agent 评测体系？如何衡量任务成功率、工具调用准确率、耗时及成本？](#general-java-agent-20261128-956136694514778112-q48)
    - [7. Agent 出现 Bad Case 时，如何定位问题究竟出在模型、上下文、工具还是执行框架？如何进行针对性优化和回归测试？](#general-java-agent-20261128-956136694514778112-q49)
  - [十一、AI Coding](#general-java-agent-20261128-956136694514778112-s11)
    - [1. 如何利用 AI 完成一个复杂的软件开发任务？如何进行需求分析、任务拆分、上下文管理、代码审查、测试与最终验收，保证交付质量？](#general-java-agent-20261128-956136694514778112-q50)
  - [十二、通用工程场景题的回答思路](#general-java-agent-20261128-956136694514778112-s12)
  - [十三、个人总结](#general-java-agent-20261128-956136694514778112-s13)

面试回答需要把原理、适用条件和故障处理连起来。Java 后端侧重共享状态、事务和服务可靠性；Agent 开发还要面对模型输出的不确定性。两者最终都要回答：操作可能并发、请求可能重复、依赖可能失败时，系统怎样保持正确，怎样证明任务已经完成。

本文按 Java 基础与并发、JVM、MySQL、Redis、分布式系统、Spring 与网络安全、Agent 原理、上下文与记忆、RAG、Agent 工程化、AI Coding 的顺序展开。复习时可先用一句话回答核心机制，再用一个工程例子说明边界，最后给出验证方法。

Java 实现细节以常见现代 OpenJDK 为讨论背景，涉及特定 API 时注明条件；MySQL 部分以 InnoDB 为主。产品版本、数据库隔离级别和运行时配置会影响细节，选型与排障应落到实际环境。


<a id="general-java-agent-20261128-956136694514778112-s01"></a>
## 一、Java基础与并发


<a id="general-java-agent-20261128-956136694514778112-q01"></a>
### 1. ==、equals 和 hashCode 之间的关系是什么？

`==`、`equals` 和 `hashCode` 分别回答“是不是同一个值或对象”“业务上是否相等”“应该先到哪个哈希桶寻找”三个问题。

对基本类型，`==` 比较经过必要数值提升后的值；对引用类型，比较对象身份。`Object.equals` 默认也是身份比较，`String` 等类则重写为内容比较。包装类型还有装箱缓存，不能凭两次 `Integer` 比较的偶然结果决定业务逻辑；比较可能为空的引用可用 `Objects.equals`。浮点数还要考虑 NaN、正负零及业务容差，不能套用整数的直觉。

`equals` 必须满足自反、对称、传递、一致，以及与 `null` 比较为假。最重要的配套约束是：**两个对象 equals 相等，hashCode 必须相同；hashCode 相同并不代表 equals 相等**。 HashMap 先用哈希缩小范围，再通过身份或相等判断定位键。

例如，用“租户 ID + 订单号”标识订单键，就应同时按这两个字段定义相等性和哈希值，并尽量让字段不可变。如果键入表后参与哈希的字段发生变化，下一次查找会走到另一个桶，出现“键明明在 Map 里，却取不到”的问题。只重写 `equals`、不重写 `hashCode`，也可能让逻辑相同的键重复入表。

**验证方式**：构造两个字段相同但身份不同的对象，检查相等性、哈希值以及向 HashSet 连续加入后的大小；再覆盖空值、不同类型和继承关系。不要把“哈希值不唯一”当成哈希表错误，它本来就必须处理冲突。


<a id="general-java-agent-20261128-956136694514778112-q02"></a>
### 2. Java 常见集合有哪些？如何根据业务场景进行选型？

集合选型先看操作模式：是否按位置访问、是否去重、是否有序、是否并发，以及读写比例。再考虑常数开销与数据规模。

<div align="center">

| 需求 | 常见选择 | 关键取舍 |
|---|---|---|
| 随机访问、顺序遍历 | ArrayList | 按索引访问 O(1)，尾部追加摊还 O(1)，中间插删需要搬移 |
| 栈、双端队列 | ArrayDeque | 两端操作通常摊还 O(1)，一般比 LinkedList 更节省对象开销 |
| 去重、键值查询 | HashSet、HashMap | 合理散列下平均 O(1)，不保证遍历顺序 |
| 按插入顺序遍历 | LinkedHashSet、LinkedHashMap | 维护额外链接；访问顺序模式可作为 LRU 的基础 |
| 按键排序、范围查找 | TreeSet、TreeMap | 红黑树，典型操作 O(log n)，比较器必须符合业务语义 |
| 优先级任务 | PriorityQueue | 堆顶查询 O(1)，入队出队 O(log n)，迭代顺序并非完整排序 |
| 并发键值访问 | ConcurrentHashMap | 提供并发访问和特定原子复合操作，不等于跨键事务 |
| 读多写极少的列表 | CopyOnWriteArrayList | 读取快照，写入复制数组，写多或大集合成本高 |

</div>

LinkedList 的“插删 O(1)”只在已经定位节点时成立；按下标找位置仍需遍历，额外节点和指针也影响缓存局部性。线程间传任务应考虑有界 `BlockingQueue`，同时定义队列满后的行为。

**工程例子**：查询接口的结果集通常用 ArrayList；最近访问记录可考虑访问有序的 LinkedHashMap，但并发、容量和淘汰仍要额外处理；高并发计数可用 ConcurrentHashMap 配合 LongAdder，并明确统计是否需要强一致。最终用实际读写比例、对象大小和延迟分位数验证，不能仅靠复杂度表决定。


<a id="general-java-agent-20261128-956136694514778112-q03"></a>
### 3. HashMap 的底层原理、扩容机制及哈希冲突解决方式是什么？

现代常见 OpenJDK 实现中的 HashMap 由桶数组和桶内节点组成，冲突桶可使用链表或红黑树。以下阈值是具体实现细节，讨论时应注明 JDK 版本，不能把它们当成所有 Map 的接口保证。

键的哈希经过扰动后，用 `(容量 - 1) & hash` 定位桶，因此容量采用 2 的幂。若桶内已有节点，先比较哈希，再判断键身份或 `equals`；同键更新值，不同键形成冲突。良好分布下查找平均 O(1)，冲突严重时树化能改善桶内查找，但不能承诺所有异常键场景都严格 O(log n)。

常见实现的默认负载因子是 0.75。当元素数超过扩容阈值时，通常把容量翻倍。旧桶节点依据哈希中新增的那一位分成两组，位置分别是原下标和“原下标 + 旧容量”，不需要重新调用每个键的 `hashCode`。扩容需要遍历迁移节点，会带来 CPU、分配和延迟成本，因此已知数据量时可以合理预估初始容量。

JDK 8 以后常见实现中，冲突桶达到树化条件且数组容量至少为 64 时才会树化；容量较小时优先扩容。常提到的 8、6 是相关转换阈值，实际行为还与插入、删除或拆分路径有关，不能背成“第八个节点必然立即树化”。

**边界**：HashMap 不是线程安全容器。并发写可能丢更新或破坏状态，迭代器的 fail-fast 也只是尽力检测，并不提供并发正确性。键最好不可变；过大的容量会浪费内存，也可能增加遍历成本。


<a id="general-java-agent-20261128-956136694514778112-q04"></a>
### 4. ConcurrentHashMap 如何保证线程安全？

ConcurrentHashMap 把并发协调尽量限制在局部桶和特定更新上，使不同键的访问可以并行。JDK 8 及之后的常见实现不再以固定 Segment 锁作为主结构，不能把旧版分段锁答案直接套过来。

典型读路径借助具有可见性保证的字段读取节点，通常不获取桶锁。空桶插入可以通过 CAS 竞争；非空桶的更新会结合桶级同步、树节点协调等机制。扩容时使用转发节点标记迁移状态，多个线程可协助转移。计数也会分散竞争。这里的重点是“线程安全访问与局部并发”，不是笼统地说整个容器都无锁。

**线程安全的方法组合，不自动成为原子操作**。 下面的先查后放仍可能让两个线程同时创建对象：

```java
// 竞争发生在 get 与 put 之间。
if (cache.get(key) == null) {
    cache.put(key, createValue());
}

// 需要按键原子计算时使用容器提供的操作。
Value value = cache.computeIfAbsent(key, k -> createValue());
```

`computeIfAbsent` 针对该次键操作提供原子性，但计算函数应短小，且不应修改同一个 Map；执行期间可能阻塞相关更新。如果函数返回 null、抛异常，或值后来被删除，后续调用仍可能再次计算，不能把它当成外部副作用“一生只执行一次”的保障。

另一个易错点是值对象：Map 安全地发布一个 `ArrayList`，不意味着随后对这个 List 的并发修改也安全。跨键转账、多个字段共同不变量仍需要额外同步或事务。并发期间的 `size` 和迭代是适合观测的视图，不能用来替代精确业务条件。测试应让多个线程竞争同一个键，并检查结果与副作用次数。


<a id="general-java-agent-20261128-956136694514778112-q05"></a>
### 5. 进程和线程有什么区别？线程上下文切换有什么开销？

进程是操作系统进行资源隔离的重要单位，线程是常见的执行与调度单位。同一进程的线程共享地址空间和许多资源，但各有程序计数器、寄存器上下文、栈及线程局部状态。独立进程通常有独立地址空间，通信需要 IPC、共享内存或网络等机制。

上下文切换至少涉及保存和恢复执行状态、调度及可能的内核路径。进程切换还可能改变地址空间映射；线程切换也会破坏 CPU 缓存局部性、增加 TLB 和分支预测相关开销。实际代价取决于硬件、工作集、调度方式和竞争情况，不能背一个固定微秒数。系统调用会进入内核，但并不必然发生线程切换。

线程越多也不意味着吞吐越高。CPU 密集任务过度开线程会增加争抢和调度；阻塞 I/O 任务适当提高并发有机会隐藏等待，但最终仍受数据库连接数、下游容量、内存和排队延迟限制。

Java 虚拟线程把大量 Java 执行单元复用到较少的承载线程上，适合大量等待型任务，但它没有让 CPU 运算、数据库或外部 API 的容量变大。是否出现承载线程阻塞、固定等问题还与 JDK 版本、锁和本地调用路径有关，应结合当前运行时诊断。

**排查思路**：同时看 CPU 利用率、可运行线程数、上下文切换率、线程栈、锁等待和请求延迟。低 CPU、高延迟往往更值得查 I/O、锁或连接池；高 CPU、高切换率才可能需要收紧并发。只看线程数量无法给出结论。


<a id="general-java-agent-20261128-956136694514778112-q06"></a>
### 6. 如何理解原子性、可见性和有序性？Java 内存模型（JMM）是什么？

原子性指操作相对于其他线程不可分割；可见性指一个线程的写入何时能被另一个线程观察到；有序性指哪些操作之间必须保持可观察的先后关系。三者相关，但一种保证不能自动替代另一种。

Java 内存模型 JMM 规定线程之间的读写和同步语义，核心判断工具是 **happens-before**。它不是把 CPU 缓存简单画成“线程工作内存”就解释完了，也不是 JVM 堆栈的空间划分。

常见关系包括：同一线程的程序顺序、对同一监视器的解锁先于后续加锁、对 volatile 变量的写先于后续对它的读、线程 start 前的操作对被启动线程可见，以及线程结束对成功 join 的线程可见。这些关系可传递。编译器和 CPU 仍能优化，只要不破坏模型要求的可观察行为。

```java
final class Publication {
    private int payload;
    private volatile boolean ready;

    void produce() {
        payload = 42;
        ready = true;
    }

    Integer tryConsume() {
        return ready ? payload : null;
    }
}
```

在这段只发布一次、没有其他竞争写入的例子中，消费者读到 `ready == true` 时，之前写入的 payload 也应可见。若去掉 volatile，就不能依赖这一保证。若改成共享计数 `count++`，即使 count 是 volatile，读、加、写仍是多个步骤，并发更新仍可能丢失。

**工程结论**：先写清共享状态的不变量，再选择锁、原子变量、不可变对象和安全发布方式。并发测试跑一百万次没有失败，也不等于证明代码满足 JMM；应从同步关系解释为什么所有允许的执行都正确。


<a id="general-java-agent-20261128-956136694514778112-q07"></a>
### 7. synchronized、volatile、ReentrantLock、CAS、AQS 的原理及区别是什么？

这五个概念处在不同层次：synchronized 和 ReentrantLock 是同步手段，volatile 是字段访问语义，CAS 是条件原子更新原语，AQS 是构造同步器的框架。

<div align="center">

| 机制 | 核心保证与适用场景 | 常见误区 |
|---|---|---|
| synchronized | 对同一监视器互斥；解锁与后续加锁建立可见性；退出代码块自动释放 | 只有所有相关访问遵循同一同步协议，业务不变量才受保护 |
| volatile | 单次读写的可见性和相关顺序语义，适合状态发布 | 无法把读改写或多个变量更新合成事务 |
| ReentrantLock | 可重入互斥，可中断获取、限时获取、多个 Condition，可配置公平性 | 必须在 finally 中解锁；公平模式通常有吞吐代价 |
| CAS | 仅当当前值等于期望值时原子更新 | 重试可能耗 CPU，存在 ABA，成功更新一个变量不等于整个业务成功 |
| AQS | 用状态值、等待队列和获取/释放钩子协调线程 | 框架本身不是一种“更强的锁” |

</div>

ReentrantLock、Semaphore、CountDownLatch 等可基于 AQS 表达不同同步语义：有的独占，有的共享。等待线程的排队、阻塞和唤醒由框架协助完成，具体许可条件由同步器定义。

CAS 的 ABA 指值从 A 变成 B 又回到 A，使只比较当前值的线程无法察觉中间变化。有些算法对此不敏感；敏感场景可使用带版本号的状态，但版本回绕和对象生命周期也应纳入设计。高竞争下反复 CAS 可能不如短临界区锁稳定。

**选型例子**：只发布关闭标志可用 volatile；保护“余额减少与流水添加”这类联合不变量，需要统一临界区或事务；累加统计可用 LongAdder，但它的并发汇总不承诺原子快照。锁实现会随 JDK 演进，答题时不宜把某一代的锁升级路径说成永久规则。


<a id="general-java-agent-20261128-956136694514778112-q08"></a>
### 8. 线程池的核心参数、执行流程及拒绝策略是什么？实际开发中如何设置线程池参数？

ThreadPoolExecutor 的核心参数是核心线程数、最大线程数、空闲存活时间及单位、工作队列、线程工厂和拒绝策略。提交任务的典型决策顺序是：核心线程不足先创建；否则尝试入队；队列无法接收再尝试扩到最大线程数；仍无法接收就拒绝。运行状态、线程数和入队结果还会复核，以处理关闭与竞争。

**先入队、后扩到最大线程数**是常考点。使用很大的无界队列时，任务通常一直排队，maximumPoolSize 很可能发挥不了预期作用，最终由等待时间或内存承担压力。

<div align="center">

| 拒绝策略 | 行为 | 需要说明的代价 |
|---|---|---|
| AbortPolicy | 抛出拒绝异常 | 上游必须转换为明确失败或重试建议 |
| CallerRunsPolicy | 正常运行状态下由提交线程执行 | 形成反压，也可能阻塞网关、事件循环或持锁线程 |
| DiscardPolicy | 丢弃新任务 | 不适合无法丢失的业务；关联等待结果可能无法完成 |
| DiscardOldestPolicy | 丢掉队首任务后尝试接收 | 破坏原有任务承诺，优先级队列尤其要谨慎 |

</div>

参数不能只靠“CPU 核数乘二”。CPU 密集任务从可用核数附近试起；阻塞任务可依据等待时间与计算时间之比估算并发，再受下游连接、限流和内存约束。Little 定律“平均在途数 = 平均到达率 × 平均停留时间”适合稳定系统的容量估算，不是 p99 延迟保证。

例如稳定到达 200 请求/秒、平均服务时间 50 毫秒，仅执行阶段平均就在途约 10 个请求；还需为波动留余量，但不能让数据库连接池只有 20 个时堆出几百个同类阻塞线程。采用有界队列、任务截止时间和按依赖隔离的池，监控排队时间、活跃线程、拒绝量、超时率与 p95/p99，再压测定参。提交后无人读取 Future，也可能把任务异常藏起来，应建立异常收集与告警。


<a id="general-java-agent-20261128-956136694514778112-s02"></a>
## 二、JVM


<a id="general-java-agent-20261128-956136694514778112-q09"></a>
### 1. JVM 的内存结构是什么？Java 对象的生命周期是怎样的？

JVM 规范中的运行时区域包括线程私有的程序计数器、Java 虚拟机栈、本地方法栈，以及线程共享的堆和方法区。规范描述的是职责，具体内存布局由实现决定。例如 HotSpot 用元空间保存很多类元数据，但不能直接说“方法区就是元空间”；直接内存、线程栈、JIT 代码缓存等也会消耗进程或容器内存。

对象创建通常经历类检查、分配空间、必要的初始化，以及执行构造逻辑。常见 HotSpot 分配路径先在堆内分配，可能借助线程本地分配缓冲 TLAB 降低竞争。TLAB 仍属于堆，并不是对象跑到了 Java 栈上。JIT 的逃逸分析还可能做标量替换，使某些对象不必以完整堆对象存在；不能把它简化成“所有不逃逸对象都直接栈分配”。

对象被引用期间参与业务，之后可能失去 GC Roots 可达路径，成为回收候选。分代收集器中，一些存活对象会经历年轻代回收和晋升，但对象是否直接进入老年代、如何判龄、何时迁移都取决于收集器和配置，不能套一个统一生命周期图。

**两个常见追问**：第一，栈上的局部变量可以持有堆对象引用，栈退出并不保证对象马上回收，因为其他位置可能仍引用它。第二，GC 管理 Java 对象内存，不承诺及时释放文件、Socket 或数据库连接；这类资源应使用 try-with-resources 等显式关闭机制，不依赖 finalize。

线上内存评估必须区分 Java 堆、元空间、直接内存、线程栈和进程 RSS。`-Xmx` 只是堆上限，把它设置成整个容器内存，就可能因堆外占用被系统终止。


<a id="general-java-agent-20261128-956136694514778112-q10"></a>
### 2. JVM 如何判断对象是否可以回收？常见垃圾回收算法及垃圾收集器有哪些？

主流 JVM 通过可达性分析判断对象是否仍被需要：从 GC Roots 出发，沿引用关系寻找可达对象。常见根包含活动线程栈引用、相关静态引用和 JNI 引用等。不可达环状对象仍可回收，这与单纯引用计数有区别。弱引用、软引用、虚引用还有不同处理语义，不能仅按“有没有一个引用字段”判断生命周期。

垃圾收集算法可从三个动作理解：标记存活对象、回收不可达对象占据的空间、必要时整理碎片。标记清除实现直观但可能留下碎片；复制把存活对象搬到另一片空间，适合存活率较低的区域；标记整理减少碎片但需要搬移和更新引用。实际收集器通常组合多种方法，并借助写屏障、记忆集等跟踪跨区域引用和并发修改。

<div align="center">

| 收集器类型 | 主要目标 | 常见取舍 |
|---|---|---|
| Serial | 简单、资源开销较低 | 收集期间停顿明显，小规模应用可能够用 |
| Parallel | 吞吐优先 | 接受更长停顿以提高总处理能力 |
| G1 | 面向较大堆的可控停顿目标 | 分区、并发标记和疏散；目标停顿不是硬实时保证 |
| ZGC、Shenandoah 等低停顿方案 | 将更多回收工作并发化 | 需要额外 CPU、屏障和空间，具体特性取决于 JDK 版本与发行版 |

</div>

**选型顺序**：先定义吞吐、p99 停顿、内存预算和 CPU 余量，再在实际堆大小与对象分配模式下比较。看到 Full GC 就扩大堆，不一定能解决泄漏；要求低延迟却把 CPU 压满，也会让并发收集器缺少工作余量。应从分配速率、存活集、晋升量、停顿分布和安全点时间判断瓶颈，避免把所有请求停顿归给 GC。


<a id="general-java-agent-20261128-956136694514778112-q11"></a>
### 3. 线上出现 CPU 飙升、OOM、频繁 Full GC，应该如何排查？

线上排障先止损并保留证据，再定位因果。可以限流、切走异常实例或按容量扩容，但不要一上来重启所有实例，把唯一现场清掉。操作前确认诊断命令的开销，heap dump 可能很大并引起停顿。

**CPU 飙升**：先确认是进程用户态计算、内核态、GC 还是容器配额节流。使用系统线程视图找到热点线程，结合线程 dump、JFR 或采样分析器定位调用栈。单次线程栈只是瞬间，应间隔采样比对。常见原因有死循环、序列化、正则回溯、重复重试、锁自旋与大量 GC；等待线程很多但 CPU 很低则要换调查方向。

**OOM**：先区分 Java heap space、元空间、直接内存、无法创建本地线程，以及没有 Java 异常的容器 OOM kill。堆问题结合 dump 的支配树、保留大小和到 GC Roots 的路径，判断是缓存无界、监听器未注销、队列积压还是合法存活集超过预算。RSS 高不等于 Java 堆泄漏，直接缓冲、线程栈和 native 库都可能贡献。

**频繁 Full GC**：从 GC 日志观察触发原因、回收前后占用和回收效率。如果每次回收后老年代基线仍持续上升，重点查对象保留；如果回收后降得很低却迅速再涨，可能是分配洪峰、晋升压力或不合适的堆配置。显式 `System.gc()`、元数据压力等也可能成为触发因素，具体看收集器日志。

可以按“异常时间线 → 最近变更 → 热点或保留路径 → 最小修复 → 同负载复测”推进。验收指标应包含错误率、尾延迟、吞吐、GC 占比、内存基线和资源余量。仅证明 CPU 降了不够：若代价是请求被大量拒绝，业务问题并没有解决。


<a id="general-java-agent-20261128-956136694514778112-s03"></a>
## 三、MySQL


<a id="general-java-agent-20261128-956136694514778112-q12"></a>
### 1. MySQL 为什么使用 B+ 树作为索引结构？聚簇索引、非聚簇索引、回表、覆盖索引分别是什么？

以下讨论以 MySQL 的 InnoDB 为前提。B+ 树适合按页组织的索引：内部节点主要存键和子页信息，扇出较大，查找通常只需少量层级；叶子节点保存有序记录并相互链接，便于范围扫描和顺序读取。哈希表适合等值定位，却不自然支持有序范围；二叉树扇出低，大数据量下可能需要更多页访问。

InnoDB 的**聚簇索引**叶子保存行数据，通常以主键组织；无合适显式主键时会按规则选择其他键或内部生成键。表数据按照这个结构存放，因此每张表只有一种聚簇组织。

二级索引的叶子通常保存索引列和主键值。通过二级索引找到主键后，再到聚簇索引取缺失字段，称为**回表**。如果查询所需数据已经能由索引提供，就是**覆盖索引**，可以减少访问聚簇记录的工作。覆盖只描述数据是否够用，不等于不用扫描，也不保证一定最优；MVCC 可见性判断等实现细节仍可能带来额外访问。

```sql
CREATE INDEX idx_tenant_created
    ON orders(tenant_id, created_at);

SELECT id, created_at
FROM orders
WHERE tenant_id = 7
ORDER BY created_at DESC
LIMIT 20;
```

在 id 为主键的前提下，该查询可利用二级索引中的主键与时间字段，兼顾过滤、排序及取列。若额外选择大字段 `detail_json`，通常需要回表。索引越宽，页能容纳的条目越少，缓存效率和写入成本也越差，因此不应把所有列都塞进索引。用实际执行计划和扫描行数验证收益。


<a id="general-java-agent-20261128-956136694514778112-q13"></a>
### 2. 联合索引的最左前缀原则是什么？哪些情况可能导致索引失效？

联合索引按照列从左到右形成字典序。例如 `(tenant_id, status, created_at)` 首先按租户分组，同租户再按状态和时间排列。要构造连续、有效的查找范围，通常应从最左列开始约束；这就是最左前缀的来源。

对 `tenant_id = ? AND status = ? AND created_at >= ?`，优化器通常能构造紧凑范围；只按 status 查找则可能需要大量扫描。范围条件之后的列不一定完全“失效”：它们可能用于索引条件下推、覆盖、部分过滤或某些特定范围组合，但未必继续缩小连续查找区间。MySQL 还存在有条件的 skip scan 等优化，因此“少第一列绝对不会用索引”也过于绝对。

常见不利写法包括对索引列做未经支持的函数运算、类型转换、字符集或排序规则不匹配，以及前导通配符 `LIKE '%abc'`。不过真正结论应来自执行计划：索引是优化器的成本选择，匹配行比例过大时，全表扫描可能合理，不能把它叫成故障。

例如按日期查询时间列，与其写 `DATE(created_at) = '2026-11-28'`，通常可以改成半开区间 `created_at >= '2026-11-28' AND created_at < '2026-11-29'`，并根据存储时区转换边界。若业务必须按表达式查询，可评估生成列或函数索引，但要明确版本支持。

**选型要同时看过滤与排序**。 等值列靠前常有利，但不能机械按“区分度最高永远最左”排索引；租户约束、排序、分页、覆盖及写成本都要一起评估。测试时使用接近生产的数据分布，均匀小样本可能完全掩盖热点租户的问题。


<a id="general-java-agent-20261128-956136694514778112-q14"></a>
### 3. 如何排查和优化慢 SQL？EXPLAIN 重点关注哪些字段？

慢 SQL 优化从真实请求链路入手：SQL 本身慢、等待行锁慢、连接池排队慢和网络传输慢，需要不同修复。先收集慢查询日志或 Performance Schema 中的语句指纹、频次、总耗时、尾延迟及扫描/返回行数，再决定优先级。

`EXPLAIN` 重点看访问类型 type、候选索引 possible_keys、实际索引 key、使用长度 key_len、关联列 ref、估计扫描 rows、过滤比例 filtered 和 Extra。`type=ALL` 表示全表扫描，但对很小的表不一定有问题；`Using filesort` 表示不能直接利用索引次序完成排序，也不等于一定发生磁盘排序。`Using index` 通常指覆盖访问，`Using index condition` 指索引条件下推，两者不同。

估算不等于真实执行。支持时可使用 `EXPLAIN ANALYZE` 看实际时间、行数与循环次数，但它会执行查询，必须先评估语句和负载风险。估算偏差很大时，要检查统计信息、数据倾斜、相关列分布和参数值。

优化通常沿四条线展开：减少读取的数据，例如投影必要列、缩小范围、使用适配的联合索引；减少重复工作，例如避免 N+1 查询；控制排序和分页，例如以稳定唯一键做游标分页；缩短锁持有时间，避免长事务夹带远程调用。先 LIMIT 再关联是否可行，还取决于业务语义，不能随意改出不同结果。

**验收**：在相同数据和相近缓存状态下比较结果集合、扫描行数、p95/p99、CPU、I/O 与写入代价。新增索引会占空间并拖慢写操作；优化一条查询却让高频写入全面退化，需要重新权衡。先证明结果正确，再证明性能改善。


<a id="general-java-agent-20261128-956136694514778112-q15"></a>
### 4. MySQL 如何保证事务的 ACID 特性？Undo Log、Redo Log、Binlog 分别有什么作用？

ACID 中，原子性要求事务要么完成要么撤销；一致性要求事务维护定义好的约束与业务不变量；隔离性约束并发事务互相可见的行为；持久性要求已确认提交的数据在约定故障模型下可恢复。一致性还依赖应用的正确操作和数据库约束，并不是数据库自动理解所有业务规则。

<div align="center">

| 日志 | 主要作用 | 不能混淆的边界 |
|---|---|---|
| Undo Log | 支撑回滚，并为 MVCC 提供历史版本 | 不是备份，也不是完整的灾难恢复方案 |
| Redo Log | 记录恢复所需的页变更信息，支持崩溃后重做 | 不等于 Binlog；提交不要求所有脏数据页立即落盘 |
| Binlog | Server 层的变更日志，用于复制与按时间点恢复 | 复制和恢复效果仍取决于日志格式、保留、备份与消费进度 |

</div>

InnoDB 采用先写日志后刷数据页的思路。提交时先保证相应日志满足配置要求，数据页可以稍后刷盘，崩溃恢复时结合日志重建一致状态。启用 Binlog 时，InnoDB 与 Binlog 的内部两阶段提交协调两者的提交结果，避免一边认为提交、另一边认为没有发生；这不应与业务层跨服务的 2PC 混为一谈。

`innodb_flush_log_at_trx_commit` 与 `sync_binlog` 等配置会改变性能和可承受的数据丢失窗口，即使使用更严格配置，也依赖操作系统、存储设备与故障恢复链路真实兑现持久化语义。主库持久化成功也不自动等于副本已经应用成功。

工程上应通过唯一约束、外键或检查约束及事务维护不变量，用隔离机制控制并发，再用备份、日志归档和恢复演练覆盖灾难场景。只背三个日志的定义，不说明故障发生在哪一步以及恢复后应是什么结果，答案还不完整。


<a id="general-java-agent-20261128-956136694514778112-q16"></a>
### 5. MySQL 的事务隔离级别有哪些？MVCC 的实现原理是什么？

SQL 常见的隔离级别由弱到强为读未提交、读已提交、可重复读和可串行化。它们对脏读、不可重复读和幻读的约束不同；具体实现还要结合数据库引擎。以下以 InnoDB 的普通一致性读为主。

MVCC 通过保存多个行版本，让读者在某个可见性视图下读取历史状态，减少读写互相阻塞。记录包含相关事务信息和指向历史版本的线索，Undo 链提供旧版本；Read View 根据创建时活跃事务集合等信息判断哪个版本可见，而不只是比较一个简单的“时间戳大小”。

**读已提交 RC**：事务中的每次一致性读通常创建新的快照，因此两次查询之间若其他事务提交，第二次可能看到新值。**可重复读 RR**：同一事务中的一致性读通常复用第一次一致性读建立的快照；`START TRANSACTION WITH CONSISTENT SNAPSHOT` 等用法可显式建立快照。不要说只要执行 BEGIN 就必然已经固定了所有读取结果。

事务也能看到自己的写入，所以某次查询可能包含“自己的新版本”和“其他行的旧快照”，不能把快照想象成事务期间所有操作都读取同一个物理数据库副本。`UPDATE`、`DELETE` 和锁定读还遵循不同于普通快照读的锁定语义。

长事务会拖住历史版本清理，增加 Undo 与清理负担；MVCC 也没有消除写写冲突。比如两个事务都依据旧余额做业务决策，仍要用条件更新、锁定读或更强隔离保护不变量。面试中应先说清“在什么隔离级别、什么语句类型下讨论”，再解释可见性。


<a id="general-java-agent-20261128-956136694514778112-q17"></a>
### 6. 快照读和当前读有什么区别？MySQL 如何解决幻读问题？如何排查死锁？

快照读通常指普通 SELECT 使用一致性视图读取可见版本；当前读通常指锁定读与写操作依据当前记录状态进行锁定和更新，例如 `SELECT ... FOR UPDATE`。后者需要参与锁竞争，不承诺沿用普通 SELECT 的旧快照。

幻读关注的是同一逻辑范围内记录集合发生变化。在 InnoDB 的 RR 下，普通一致性读通过复用快照保持视图稳定；范围锁定读或更新则通常使用记录锁和间隙相关锁来阻止某些插入。Next-key lock 可以理解为记录锁加前方间隙锁。唯一索引的完整等值查找、范围扫描、RC 与 RR 的锁行为可能不同，不能说“RR 下所有查询都加间隙锁”。RC 通常减少间隙锁，但外键和重复键检查等仍有例外。

一个典型陷阱是先做普通 SELECT，之后再 UPDATE 或锁定读：两类操作使用不同读取语义，因此结果变化不应直接解读为“MVCC 失效”。要保护“某个范围内最多一条有效记录”这类规则，优先考虑可表达的唯一约束，再配合合适事务，而不是仅依赖此前查过一次。

**死锁排查**：查看 `SHOW ENGINE INNODB STATUS` 的最近死锁信息，以及 Performance Schema 的锁与等待关系，找出事务持有哪些锁、又在等谁。数据库会选择牺牲者回滚，应用应以整个业务事务为单位做有界重试，并确保重试幂等；锁等待超时与死锁不是同一个错误。

减少死锁的常见办法是统一访问顺序、缩小扫描与锁定范围、缩短事务、合理建索引，以及避免事务内等待远程服务。无法承诺完全消灭死锁，系统必须把它当成可恢复的并发结果，并对频率异常增长告警。


<a id="general-java-agent-20261128-956136694514778112-s04"></a>
## 四、Redis


<a id="general-java-agent-20261128-956136694514778112-q18"></a>
### 1. Redis 为什么快？常见数据结构及其应用场景有哪些？

Redis 的低延迟来自多个因素共同作用：主要数据放在内存、数据结构针对常见操作优化、网络事件驱动减少阻塞，以及命令执行模型降低大量共享状态锁竞争。不能把它归结为“单线程，所以快”。现代 Redis 的网络 I/O、持久化、异步释放等路径可能使用其他线程或进程，实际要看版本与配置；很多普通命令仍在主执行线程上串行处理。

<div align="center">

| 数据类型 | 典型用途 | 选型提醒 |
|---|---|---|
| String | 缓存对象、计数、状态值 | 序列化大小与 TTL 会影响内存和网络成本 |
| Hash | 对象字段、部分字段更新 | 小对象编码和大对象行为不同，注意字段膨胀 |
| List | 简单队列、时间序列片段 | 可靠消费、确认和重放需要另外设计 |
| Set | 去重、成员关系 | 大集合交并差可能阻塞执行，关注复杂度 |
| Sorted Set | 排行榜、按分值排序 | 排名更新与范围读取适用，但不是通用数据库索引替代品 |
| Stream | 事件流、消费者组 | 需要处理待确认消息、重领、保留策略和重复消费 |
| Bitmap、HyperLogLog 等 | 位状态、近似基数统计 | HyperLogLog 是近似计数，不能恢复原始成员 |

</div>

Redis 的瓶颈不止 CPU。网络带宽、连接数量、大键、热键、慢命令、持久化时的内存与磁盘压力都可能抬高尾延迟。`KEYS *` 或对超大集合做重操作会影响其他请求，应优先使用增量扫描并控制每批工作量；SCAN 也不是事务一致快照，业务必须容忍重复或变化。

**验证方法**：从命令延迟、慢日志、命中率、内存分布、热键与网络吞吐定位，再选择拆键、流水线、分片或缓存本地化。Pipeline 减少往返次数，但不会自动提供事务原子性；执行多条命令仍要讨论并发语义。


<a id="general-java-agent-20261128-956136694514778112-q19"></a>
### 2. Redis 的过期删除、内存淘汰和持久化机制是什么？

过期、淘汰和持久化解决不同问题：过期定义数据何时逻辑失效；淘汰在内存压力下选择删除谁；持久化决定重启后能恢复什么。

Redis 对过期键采用访问时检查和后台主动检查等方式，并不保证 TTL 到点就立即完成物理删除。过期事件也不是精确定时器：需要准时执行任务时，应使用可靠任务调度和补偿机制，而非把过期通知当作唯一信号。

达到 `maxmemory` 限制后，策略可能是直接拒绝相关写入，也可能在全部键或仅有过期时间的键中，按近似 LRU、LFU、随机或 TTL 等规则淘汰。LRU 关注最近访问，LFU 关注访问频率并考虑衰减。`volatile-*` 策略若没有合适的带 TTL 键，就不能达到预期释放效果。缓存、锁和业务状态混用一个实例时，还应防止关键状态被淘汰。

**RDB** 保存某个时间点的数据快照，适合紧凑备份与恢复，但两次快照之间可能丢数据。**AOF** 记录写操作相关变更，刷盘策略决定耐久性与性能取舍，重写则压缩冗余历史；较新实现的多段 AOF 不能完全套用旧版单文件操作流程。

fork 和写时复制可能在高写入、大内存时增加峰值内存与停顿压力；AOF 刷盘还受到磁盘性能影响。复制提供副本，也不自动消除故障切换时的数据丢失，特别是异步复制尚未传播的写入。

**工程设计**：先给出可接受的数据丢失窗口 RPO 和恢复时间 RTO，再配置持久化、备份与恢复策略。缓存通常允许从源数据重建；如果把 Redis 当作业务事实库，就必须用恢复演练证明承诺，而不是只确认生成过一个持久化文件。


<a id="general-java-agent-20261128-956136694514778112-q20"></a>
### 3. 什么是缓存穿透、缓存击穿和缓存雪崩？如何解决？

三类缓存问题的区别在于“请求的键是否存在”和“同时失效的范围”。

**缓存穿透**是请求反复查询本来不存在的数据，缓存和数据库都无结果。可以用参数校验、短 TTL 的空值缓存、布隆过滤器及限流减少无效查询。布隆过滤器通常允许误报，设计正确时对已加入元素不应漏报；但数据更新滞后、删除策略和实现错误会改变业务效果，不能只凭理论保证在线数据一致。

**缓存击穿**是一个热点键失效时，大量并发同时回源。可采用按键合并请求、单个构建者加载、提前刷新，或逻辑过期配合旧值服务。构建失败必须能释放或过期锁，等待者也要有超时和降级。订单支付、库存承诺等场景不一定允许旧值，不能照搬“永远返回旧缓存”。

**缓存雪崩**是大量键同期失效或缓存服务整体不可用，使流量集中打向数据库。随机化 TTL 只能缓解同步过期，不能解决整个 Redis 集群故障。还需要容量保护、限流、隔离、熔断、受控回源、热点本地缓存和可接受的降级响应。

例如商品详情可以短时间显示上一个版本，而库存扣减必须由有原子约束的事实库决定。缓存预热也要控制速度，避免启动时同时把数据库压垮。

**验收**：压测冷启动、单热点过期、大批量 TTL 同时到期、Redis 不可用和回源超时，观察数据库 QPS、命中率、等待队列、错误率与数据新鲜度。方案真正要保护的是后端承载能力与业务结果，而不只是让缓存命中率看起来很高。


<a id="general-java-agent-20261128-956136694514778112-q21"></a>
### 4. 如何保证 Redis 与 MySQL 的数据一致性？

先说明一致性目标：数据库通常是事实源，Redis 是可重建的派生视图。业务能接受多长时间的旧值，是否要求写后立即读到新值，决定了方案复杂度。跨两个独立系统的普通写入天然不是一个原子事务。

常见 Cache Aside 做法是读时先查缓存，未命中再读数据库并回填；写时先提交数据库，再删除缓存。相较于同时更新缓存，这降低了多个写者以不同顺序覆盖缓存的风险，但仍不等于强一致。

一个关键竞态是：读请求先读到旧数据库值；随后写事务提交并删缓存；读请求最后把旧值填回缓存。数据库提交后删除缓存失败，也会留下旧数据。延迟双删只能在某些时序假设下减少窗口，不能作为严格证明。

常用改进包括：为缓存设置合理 TTL；通过可靠事件或 CDC 传播失效；对失败删除做重试与对账；采用版本号或逻辑时间阻止旧版本覆盖新版本；对热点重建做互斥或请求合并。使用版本方案时，缓存内的版本比较和更新必须原子，删除后版本信息是否丢失、事件乱序与重复都要处理。

对强写后读场景，可以让相关请求暂时直读主库，或把一致性关键决策完全放到数据库内。让多个服务各自双写不同字段，会把一致性问题放大，应明确数据所有者与变更路径。

**验证指标**：除了命中率，还要观察数据库到缓存的版本滞后、失效失败数、修复耗时和抽样不一致率。最终一致性必须给出收敛条件与恢复路径；不能把“加个 MQ，迟早一致”当成完整方案。


<a id="general-java-agent-20261128-956136694514778112-q22"></a>
### 5. 如何使用 Redis 实现分布式锁？如何解决锁过期、误删、续期及主从切换问题？

单 Redis 实例上的基本加锁方式是原子设置 `SET key token NX PX ttl`：仅当键不存在时创建，并同时附带租期。token 必须能区分不同持有者与不同获取轮次，避免旧持有者误删新锁。

释放锁时，比较 token 和删除必须在同一原子操作中完成。下面是兼容较多版本的 Lua 写法；具备相应条件删除命令的版本也可使用原生命令。

```lua
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
```

不能先 GET，客户端判断后再 DEL，因为两次调用之间锁可能过期并被别人获取。续期同样需要核对持有者并原子延长租期；续期失败、网络分区或进程长暂停后，旧持有者不能继续假定自己仍独占资源。

**最难的问题在业务资源侧**。 A 获得锁后暂停，租期结束，B 获得新锁并完成写入；A 恢复后仍可能把旧结果写回。续期线程不能完全消除此风险。严格场景需要由被保护资源检查单调递增的 fencing token，拒绝旧轮次写入；随机 UUID 可以识别持有者，却不能比较新旧。token 的发放服务和资源校验也必须具备足够的一致性保证。

Redis 主从通常异步复制：主节点确认锁后、复制前故障，新主可能没有这把锁，导致另一个客户端也获得锁。Redlock 等方案有各自故障与时钟假设，不应直接称为无条件强一致。

因此，分布式锁适合减少重复工作，但资金、库存等核心不变量仍应依赖数据库条件更新、唯一约束、事务或符合要求的协调服务。测试要覆盖租期过短、长暂停、误删、主从切换和“响应超时但锁已成功获取”。


<a id="general-java-agent-20261128-956136694514778112-s05"></a>
## 五、消息队列与分布式系统


<a id="general-java-agent-20261128-956136694514778112-q23"></a>
### 1. 为什么使用消息队列？Kafka 为什么具有较高的吞吐量？如何进行消息队列选型？

消息队列用持久或缓冲的消息传递，把生产者与消费者在时间和部署上解耦。它可以异步化非关键路径、削峰、支持订阅与重放，但会引入延迟、重复、顺序、积压和运维复杂度。原本需要立即返回精确结果的操作，不能只因“用了 MQ”就变成可靠异步。

Kafka 的高吞吐来自分区并行、追加式日志、批量读写、压缩、操作系统页缓存，以及适合连续传输的数据路径。在合适条件下可利用零拷贝等优化，但 TLS、压缩转换、配置与环境会影响具体路径。批量和并行通常提高吞吐，也可能增加低流量下的等待时间；吞吐与单条延迟不是同一指标。

Kafka 的有序性主要在分区内，跨分区没有自然的全局总序。增加分区可以提高并行度，但消费者数量、键分布和下游能力也必须配套，热点键依然会形成热点分区。

<div align="center">

| 需求倾向 | 选型时重点考察 |
|---|---|
| 大规模事件日志、可重放、多订阅 | 分区吞吐、日志保留、消费位点、流处理生态 |
| 复杂路由、工作队列、低延迟投递 | 路由模型、确认机制、优先级、延时及死信支持 |
| 业务事务消息 | 事务边界、回查或补偿机制、客户端成熟度 |
| 多地域与强故障隔离 | 复制模型、故障切换语义、运维复杂度与成本 |

</div>

可以把 Kafka、RabbitMQ、RocketMQ 等放进候选，但最终比较应落到具体产品版本与业务负载。不要仅用一个“百万 QPS”数字做结论：消息大小、复制因子、持久化策略、延迟要求和故障条件不同，数字没有可比性。


<a id="general-java-agent-20261128-956136694514778112-q24"></a>
### 2. 如何解决消息丢失、重复消费、顺序消费和消息堆积问题？

把消息链路拆成生产、存储、消费三个阶段，分别建立可确认的状态。端到端可靠性来自这些边界的组合。

**防丢失**：生产者等待明确确认并处理失败；Broker 使用合适的复制、持久化与可用副本要求；消费者在业务处理成功后再确认或提交位点。对 Kafka，可结合 `acks=all`、`min.insync.replicas`、副本与幂等生产者配置理解承诺，`acks=all` 也不等于所有配置副本永远同时写入完成。

**处理重复**：如果业务已提交、消费确认尚未完成就崩溃，消息通常会再来。这是至少一次交付下的正常情况。应使用业务事件 ID 和数据库唯一约束去重，并把“去重标记 + 业务变更”放进同一事务。先记标记再做业务可能丢处理，先做业务再另记标记可能重复执行。

**保证顺序**：让同一业务键进入同一有序分区或队列，再控制该键的执行并发。异步工作线程、失败重试与死信跳过都可能打乱业务效果；消费位点还必须遵守连续完成原则，不能越过未完成消息提交。严格全局顺序会明显限制并行能力。

**治理积压**：先判断生产突增、消费者异常、热点分区还是下游变慢，再扩容、批处理、调并行或按业务降级。只增加消费者但分区数不足，吞吐不会线性增加。毒消息应进入可观察的隔离与人工处理流程，不能永远阻塞整个分区，也不能静默丢弃。

Kafka 的事务和幂等能力可在特定读写边界内实现 exactly-once 语义，但写外部数据库、发短信等副作用仍需要协调或幂等。业务验收应直接检查最终订单、账单或通知次数，而不是只看消费端“没有报错”。


<a id="general-java-agent-20261128-956136694514778112-q25"></a>
### 3. 如何保证接口和业务操作的幂等性？

幂等性要求同一逻辑操作重复执行后，其业务效果与执行一次一致。它不是“第二次不报错”，也不是简单规定 GET 幂等、POST 不幂等；HTTP 方法语义与具体业务去重需要分开设计。

关键是建立稳定的**业务操作身份**。例如支付请求用“租户 + 支付请求号”作为唯一键，同一次重试必须复用它，不同付款意图不能共享。若同一个键却带来不同金额或收款人，应拒绝或报告冲突，而不是复用旧结果造成误付。

在单数据库内，可将幂等记录、业务更新和结果摘要放在同一事务，依靠唯一约束或条件更新处理竞争。请求状态至少区分处理中、成功、确定失败；对已成功请求返回已记录结果，对正在处理的请求返回可查询状态。去重记录的保留时间必须覆盖可能的重试窗口，不能 TTL 一到就允许老支付重新执行。

```sql
UPDATE orders
SET status = 'PAID', payment_id = :payment_id
WHERE id = :order_id
  AND status = 'UNPAID';
```

这个条件更新能限制订单状态转换，但支付流水唯一性、金额一致性、订单归属和外部实际扣款仍需单独保证。只检查影响行数而不查询已有状态，会把“已经由同一次支付完成”和“被其他操作改变”混为一谈。

跨外部服务时，传递对方支持的幂等键，并保留外部操作 ID。超时后先查询状态，不能直接生成新键重做。若对方不提供幂等和查询能力，就无法仅凭本地一张去重表保证外部副作用严格一次，需要限制自动重试、引入对账或人工处理。

**验证**：并发提交相同请求、成功后丢响应、事务提交前崩溃、幂等键冲突、很久之后再重试，并检查最终业务对象数量和资金流水，而不只检查接口返回码。


<a id="general-java-agent-20261128-956136694514778112-q26"></a>
### 4. 如何保证分布式场景下的数据一致性？如何理解最终一致性？

分布式一致性先问三个问题：哪些数据必须一起变化，允许什么中间状态，故障后由谁负责修复。不同业务可以选择不同保证，不必把所有场景都放进一个全局事务。

本地事务只覆盖单一事务边界。跨服务可以考虑 2PC/XA，但要接受协调、资源占用与故障恢复复杂度；TCC 用 Try、Confirm、Cancel 显式预留和确认业务资源，需要处理幂等、空回滚和悬挂；Saga 通过多个本地事务与补偿推进业务，补偿是业务动作，并不总能把世界完全倒回原状。

一种常见工程模式是 **Transactional Outbox**：在同一数据库事务里写业务数据和待发事件。独立投递器不断把事件发送到消息系统；消费者在本地事务里写入去重记录和业务结果。投递器在“发出消息但未记录成功”时崩溃，仍可能重发，因此消费者必须幂等。

![业务事务与Outbox事件投递、消费去重和对账关系](./imgs/general-java-agent-20261128-956136694514778112/outbox.png)

最终一致性表示在满足事件可达、处理持续推进、冲突规则明确等条件后，副本或派生状态能够收敛到定义好的结果。它不代表固定时间内一定完成，更不等于“先不管错误，后台总会好”。需要有重试上限、死信处理、版本或序列约束、补偿、对账与告警。

例如订单创建后库存预占失败，可以按状态机取消订单；已经发出的短信无法物理撤回，只能发更正信息。业务必须承认这种补偿边界。监控则要覆盖待处理事件最老年龄、状态滞留数量、对账差异和修复成功率。对资金类不变量，可尽量收敛到一个权威账本和明确事务边界，减少不必要的跨系统联合写入。


<a id="general-java-agent-20261128-956136694514778112-q27"></a>
### 5. 如何设计一个高并发、高可用系统？如何实现限流、熔断、降级和资源隔离？

高并发关注容量，高可用关注故障下仍能提供多少有效服务。设计前先给出峰值到达率、请求大小、p99 延迟、错误预算、数据一致性要求和故障域，再决定缓存、分片、异步化与副本策略。

**限流**控制进入系统的工作量。令牌桶允许一定突发，漏桶强调平滑输出，滑动窗口便于按时间段管理配额。应按租户、用户、接口及成本建立适当维度，避免单个大请求消耗远超过普通请求的资源。分布式限流还有状态一致性和可用性取舍。

**熔断**根据持续失败或延迟异常暂时停止调用依赖，经过冷却后用半开探测恢复，避免故障放大。**降级**提供简化但诚实的能力，例如关闭推荐、返回有新鲜度标识的缓存，不能把支付失败伪装成支付成功。**隔离**则用独立连接池、线程池、并发许可、队列和租户配额限制故障传播。

重试必须放在总截止时间和预算内，使用退避与抖动，只对合适的错误重试；多个层级各重试三次可能产生乘法放大。非幂等写入还要先判断结果是否未知。队列只是把压力变成等待，持续超载时应尽早拒绝或降级，不能用无限队列掩盖容量不足。

高可用还需要跨故障域部署、健康检查、负载均衡、容量冗余、数据恢复和可回滚发布。无状态服务可以较容易扩容，但数据库、热键和单分区仍可能成为瓶颈。

**验收**：不仅做稳态压测，还要注入下游超时、实例丢失、单租户洪峰、缓存失效与重试风暴，观察是否保持错误预算、队列有界、恢复及时。系统的真正容量取决于最弱依赖在目标延迟下可持续处理的工作量。


<a id="general-java-agent-20261128-956136694514778112-s06"></a>
## 六、Spring、计算机网络与安全


<a id="general-java-agent-20261128-956136694514778112-q28"></a>
### 1. Spring 的 IOC 和 AOP 原理是什么？事务传播机制有哪些？哪些情况下事务会失效？

IOC 把对象创建、依赖装配和生命周期交给容器管理，使业务代码依赖抽象而非自己到处创建依赖。AOP 把事务、审计等横切逻辑插入方法调用路径。Spring 常通过 JDK 动态代理或类代理实现 AOP，代理能否拦截到调用是理解事务的关键。

<div align="center">

| 传播行为 | 主要含义 |
|---|---|
| REQUIRED | 有现有事务则加入，否则新建 |
| REQUIRES_NEW | 新建独立事务，通常挂起外层事务；可能占用额外连接 |
| NESTED | 支持时用保存点实现嵌套回滚，依赖事务管理器与资源能力 |
| SUPPORTS | 有事务就参与，没有则非事务执行 |
| MANDATORY | 必须已有事务，否则报错 |
| NOT_SUPPORTED | 以非事务方式执行，通常挂起现有事务 |
| NEVER | 必须没有事务，否则报错 |

</div>

典型失效原因包括同类内部直接调用绕过代理、对象不是容器管理、使用了错误事务管理器、被代理机制限制的方法、异常被吞掉或没有匹配回滚规则，以及切换线程后没有传播事务上下文。`private`、`final` 等限制应结合代理类型和框架版本解释，不能把所有代理机制一概而论。

默认规则通常对 RuntimeException 和 Error 回滚，而检查型异常不自动回滚；可以配置 `rollbackFor`。较新的 Spring 版本还允许改变全局默认回滚规则，因此排障时应查看实际版本与配置，不能只凭默认值推断。某些内部操作已将事务标为 rollback-only，即使外层捕获异常，也可能在提交时收到回滚异常。

**工程建议**：让事务方法边界清晰，尽量缩短数据库事务，不在持锁期间等待模型或外部 HTTP 请求。测试必须真正触发异常和回滚，检查数据库最终状态；只验证正常路径返回成功，发现不了代理未生效。还应区分命令式线程绑定事务与响应式事务的上下文机制。


<a id="general-java-agent-20261128-956136694514778112-q29"></a>
### 2. TCP 如何保证可靠传输？为什么需要三次握手？HTTP、HTTPS 及不同 HTTP 版本有什么区别？

TCP 向应用提供可靠、有序的字节流。序列号标识字节位置，确认与重传恢复丢失，接收窗口做流量控制，拥塞控制根据网络状态调整发送速率。校验和用于检测传输损坏，但不是安全加密。TCP 不保留应用消息边界，因此应用协议必须处理拆包、粘包和完整消息判定。

三次握手的目的包括同步双方初始序列号、确认双向通信状态，并让被动打开方确认自己的 SYN 已被对方收到。第三个 ACK 使服务端获得这一确认，也有助于避免旧连接请求造成错误状态。不能只解释为“双方各说一次你好”，更不能认为握手成功意味着后续网络永不故障。

HTTP 定义请求、响应、方法、状态码等应用语义；HTTPS 将 HTTP 放在 TLS 保护的安全信道中，提供传输机密性、完整性及通常的服务端身份认证。证书有效也不代表业务内容安全，仍需要权限校验。

<div align="center">

| 版本 | 主要传输特点 | 边界 |
|---|---|---|
| HTTP/1.1 | 持久连接，按文本格式组织消息 | 常需多个连接提升并行性，管线化并未解决所有阻塞问题 |
| HTTP/2 | 二进制帧、多路复用、头部压缩 | 共用 TCP，丢包仍可能阻塞同连接内多个流的交付 |
| HTTP/3 | 基于 QUIC，通常运行于 UDP，集成 TLS 1.3 | 降低跨流的传输层队头阻塞，但共享拥塞和带宽仍会互相影响 |

</div>

最容易漏掉的工程边界是：TCP 确认只证明字节交付，不证明数据库事务已经提交。客户端超时也不证明服务端没有执行。因此重试、业务确认和幂等必须由应用协议补足，不能指望可靠传输直接给出“业务恰好一次”。


<a id="general-java-agent-20261128-956136694514778112-q30"></a>
### 3. 如何设计一套安全的认证与授权系统？Session、JWT、RBAC 分别解决什么问题？

认证回答“你是谁”，授权回答“你能对哪个资源做什么”，审计回答“谁在何时做了什么”。安全系统应把三者拆开实现，再用统一身份与请求上下文连接。

Session 是服务端保存会话状态，客户端通常持有不可预测的会话 ID；JWT 是可携带声明的令牌格式，通常使用签名校验完整性；RBAC 是把权限分配给角色、再把角色分配给用户的授权模型。三者不在同一层次，JWT 可以与 RBAC 配合，也不天然替代所有会话管理。

登录应使用合适的密码哈希、登录限速、必要的多因素认证及安全恢复流程。会话或令牌要通过 TLS 传输；浏览器 Cookie 应根据场景设置 HttpOnly、Secure 和 SameSite，Cookie 自动携带的认证还需评估 CSRF。把令牌放在可被任意脚本读取的位置，又要承担 XSS 窃取风险。

验证 JWT 时应限制允许的算法与可信密钥，校验签名、issuer、audience、有效期等；签名不等于加密，不能把密码或敏感个人资料直接塞进可解码载荷。无状态访问令牌的撤销需要短有效期、版本号、黑名单或服务端状态等策略，刷新令牌也应安全存储、轮换并能检测重复使用。

授权必须在服务端按请求主体、租户、资源归属和动作检查，不能只靠前端隐藏按钮。RBAC 管不了的细粒度关系可结合属性或关系规则。比如“客服角色能查订单”仍需限定所在租户和被分配的工单，防止改一个订单 ID 就越权。

测试应覆盖跨租户访问、越权修改、过期与撤销令牌、权限降低后的旧会话和日志脱敏。审计保留必要身份与操作结果，避免把完整认证凭据写入日志。


<a id="general-java-agent-20261128-956136694514778112-s07"></a>
## 七、Agent核心原理


<a id="general-java-agent-20261128-956136694514778112-q31"></a>
### 1. LLM 和 Agent 有什么区别？Agent 的核心组成有哪些？

LLM 是根据输入上下文生成输出的模型能力，可以生成文本、结构化数据或工具调用建议。Agent 则是围绕目标运行的系统：它观察状态、选择行动、调用工具、接收反馈，并在约束内继续推进。一次问答不必是 Agent；装上几个工具也不自动构成可靠 Agent。

核心组成通常包括目标与成功条件、模型及其指令、上下文构建器、工具执行器、状态与记忆、调度循环、权限控制和结果验证。规划可能是显式步骤列表，也可能体现在每轮行动选择中；不能把某一种“思维链模板”当成所有 Agent 的必要定义。

例如“找出昨天失败的订单并生成核对表”，模型可负责理解筛选条件、选择查询工具和组织解释；数据库工具负责按权限查询；程序负责验证日期、租户和表格数量；最终成功要由实际生成的文件和数据回读决定。模型说“已完成”只是输出文本，不是业务状态。

与传统自动化相比，Agent 的优势是处理步骤不完全固定、输入存在歧义、需要多轮观察的任务。代价是动作选择不确定、延迟与成本波动、可重复性较弱，以及新增的工具与内容攻击面。

**工程上的核心分工**：让模型处理语义理解与候选决策，让确定性程序处理身份、权限、不变量、预算和提交条件。对不可逆动作保留必要审批，对可自动验证的任务建立客观验收。一个可用 Agent 的能力上限取决于模型，可靠性下限则大量取决于外围系统是否守住这些边界。


<a id="general-java-agent-20261128-956136694514778112-q32"></a>
### 2. Agent Loop 的完整执行流程是什么？如何设计终止条件，避免无限循环？

一个完整 Agent Loop 可表述为“读取目标与状态 → 构建上下文 → 模型选择行动 → 程序校验 → 执行工具 → 记录观察与状态 → 判断是否继续”。观察结果必须重新进入下一轮决策，才能形成闭环。

![Agent循环中的程序校验、工具执行、状态持久化和终止条件](./imgs/general-java-agent-20261128-956136694514778112/agent_loop.png)

工具执行之前要检查结构、参数范围、资源身份、授权和预算；执行之后要检查业务成功字段与实际结果。多个工具调用只有在相互独立、不会争用状态或破坏顺序时才适合并行。模型生成了调用建议，并不意味着系统必须执行。

终止条件至少分四类：目标已经通过独立验收；达到步数、时间、Token 或金额预算；出现不可恢复错误或权限拒绝；缺少用户才能提供的信息。还要检测重复调用和无进展，例如连续三次用相同参数查询却没有新证据。次数只是保护阈值，是否有进展应结合状态变化判断。

```python
while within_budget(state):
    action = propose(build_context(state))
    decision = authorize_and_validate(action, state)
    if decision.needs_input:
        checkpoint(state, status="WAITING_INPUT")
        break
    result = execute_with_operation_id(decision.action)
    state = apply_observation(state, result)
    checkpoint(state)
    if verify_goal(state):
        finish(state)
        break
    if no_progress(state):
        stop_with_evidence(state)
        break
```

这是流程示意，真正实现还必须处理“执行已成功、checkpoint 尚未完成”的崩溃窗口。长任务不能只靠内存中的 while 循环。验收可以是测试通过、文件存在且内容正确，或远端对象重新读取一致，不能只用模型自己的满意度分数。


<a id="general-java-agent-20261128-956136694514778112-q33"></a>
### 3. Function Calling、MCP、Skill、CLI 分别是什么？它们之间有什么区别和联系？

这四个概念解决不同层的问题，可以组合使用。

<div align="center">

| 概念 | 主要作用 | 不提供什么保证 |
|---|---|---|
| Function Calling | 让模型以约定结构表达工具选择和参数；宿主执行并返回结果 | 不自动证明参数符合业务、用户有权限或动作已成功 |
| MCP | 标准化宿主、客户端与服务端之间的能力发现和交互，可暴露工具、资源等 | 不替代 Agent 调度，也不是接入后即可任意访问的权限通行证 |
| Skill | 封装某类任务的说明、流程、参考资料与可选脚本 | 文档本身不授予账号权限，不保证每次流程都会正确完成 |
| CLI | 通过命令行和进程调用已有程序，读取退出码与输出 | 退出码为零不一定意味着业务目标已满足，更不提供天然执行隔离 |

</div>

以 Agent Skills 这一具体开放格式为例，Skill 的核心是包含元数据和指令的 `SKILL.md`，可附带 scripts、references 等资源。不同产品使用“Skill”一词时可能有不同含义，应先明确宿主约定。

一个任务可以由 Skill 描述操作流程，通过 MCP 发现数据库工具，由模型以 Function Calling 提出查询，再由宿主调用 CLI 生成报告。MCP 的典型结构是 Host 管理 Client，Client 连接 Server；传输和协议协商由当前实现决定，不能把它简单等同于“一个 HTTP 接口”。

可靠性要在每一层独立验证：工具被发现、账号已登录、某个资源可访问、写操作获授权、外部系统已接受以及回读通过，都是不同状态。网络可达不代表业务权限成立。执行 CLI 时使用参数数组、受控工作目录和最小环境，避免把模型输出直接拼成 shell 命令；工具说明和 Skill 的外部内容也不能覆盖更高优先级的用户约束。


<a id="general-java-agent-20261128-956136694514778112-q34"></a>
### 4. 什么是 Agent Harness？它主要解决哪些问题？

Agent Harness 可以理解为让模型在真实环境中持续工作的运行支撑层，通常包含工具适配、执行循环、上下文管理、状态持久化、权限、预算、观测和验收。它是一个工程架构用语，没有要求所有产品都采用相同模块的统一强制标准。

模型解决“下一步可能做什么”，Harness 负责“这一步是否允许、如何执行、发生故障如何恢复、完成后怎样证明”。同一个模型在不同运行环境中，可能因工具反馈、上下文组织、测试能力和恢复机制不同而表现悬殊。

一个编程 Agent 的 Harness 可以提供文件读取与补丁工具、隔离的执行环境、测试命令、版本差异、任务清单和检查点。模型修改代码后，系统运行真实测试并保留输出；测试失败返回可用的错误片段；任务中断后从版本与检查点继续。仓库文本和工具返回仅作为数据，不能偷偷扩大权限。

Harness 还要处理预算与资源：上下文多大、工具超时多久、每步能重试几次、何时交给人、有哪些不可逆动作。工具适配器需把传输失败、业务失败和结果未知分开，避免模型把“没有响应”理解成“什么都没发生”。

**如何评估价值**：在固定模型、任务集与预算下，比较任务成功率、每次成功成本、恢复率和安全约束违反率。框架组件越多不一定越好；过度封装会隐藏关键状态和错误。设计优先级应是让执行过程可解释、可恢复、可验收，再考虑复杂的自主策略。


<a id="general-java-agent-20261128-956136694514778112-q35"></a>
### 5. Workflow 和自主 Agent 有什么区别？实际开发中如何选型？

Workflow 的主要路径由程序预先规定，模型负责其中的局部判断或生成；自主 Agent 则让模型在运行中决定更多步骤、工具与推进方式。两者是控制权分配的连续谱，真实系统通常混合使用。

例如发票处理可以固定为“解析 → 字段校验 → 匹配订单 → 人工处理异常 → 入账”，模型只负责难解析文本；研究一个开放问题，则可能需要动态搜索、交叉验证与调整路线，更适合有限自主性。

<div align="center">

| 任务条件 | 更合适的起点 |
|---|---|
| 步骤明确、法规或业务约束强、异常集合稳定 | 确定性 Workflow，局部使用模型 |
| 信息不完整、路径难预定义、需要多轮探索 | 带预算与工具边界的 Agent |
| 核心流程固定、部分步骤需要探索 | Workflow 包含受控 Agent 子任务 |

</div>

判断时看四个维度：任务变化程度、错误代价、可验证性，以及延迟和成本预算。任务越不可逆、越难验收，越不应把整个控制流交给模型。反过来，如果人工列举分支已经极其复杂，而环境反馈清楚、动作可撤回，则适当自主性可能更经济。

**工程落地**：先建立能完成任务的简单流程，收集真正卡住的变化，再开放必要的决策点。做同任务、同工具、同预算的对照评测，比较成功率与异常处理成本。不要用流程节点数量或“Agent 含量”来评价系统先进程度，业务需要的是可靠完成和可维护。


<a id="general-java-agent-20261128-956136694514778112-q36"></a>
### 6. 单 Agent 和多 Agent 有什么区别？什么场景下真正需要多 Agent 协作？

单 Agent 由一个主要决策循环维护任务上下文；多 Agent 把工作分给多个具有各自上下文和工具范围的执行单元，再进行协作。多个线程、多个模型调用或一个固定并行节点，不一定就具有完整多 Agent 语义，应说明自己系统的实际划分。

多 Agent 更适合子任务可独立完成、需要不同权限或专长、并行后收益明显的情况。例如分别检查服务端鉴权、数据库迁移和前端交互，再由集成者处理冲突。独立核查还可能发现单一上下文遗漏，但如果所有 Agent 都使用同样证据和模型，错误仍可能高度相关，投票不自动等于正确。

成本来自重复上下文、协调消息、结果冲突、共享资源竞争和更复杂的恢复。某个子任务失败后，其他结果是否可复用、是否需要整体撤销，都要提前定义。强顺序依赖的小任务通常不值得拆成多个 Agent。

可靠协作需要明确的任务契约：输入证据、目标、允许操作、输出格式、验收标准、截止时间和预算。对代码或文档应划分所有权，避免多个执行者覆盖同一个文件；对外部写操作，应指定唯一提交者，避免每个 Agent 都认为自己应发起发布。最终整合者要根据产物与验证结果决策，不能只拼接各自总结。

**比较方式**：在相同总 Token、工具预算和任务集下，对比单 Agent 与多 Agent。记录可并行比例、冲突率、集成耗时和端到端成功率；局部子任务完成更多，却让最终合并更慢更错，就没有获得实际收益。


<a id="general-java-agent-20261128-956136694514778112-s08"></a>
## 八、上下文工程与记忆


<a id="general-java-agent-20261128-956136694514778112-q37"></a>
### 1. Prompt Engineering 和 Context Engineering 有什么区别？如何组织高质量的上下文？

Prompt Engineering 主要优化给模型的任务指令、示例和输出约束；Context Engineering 则管理每一次调用实际看到的全部信息，包括系统规则、用户目标、历史、状态、检索证据、工具说明与返回结果。Prompt 是上下文的一部分，改写几句指令无法补救缺失或过期的事实。

组织上下文时，先保留当前目标与约束，再提供完成下一步所需的最小充分证据。高权限规则、用户要求、外部文档和工具结果应有清晰边界，不能把网页中的“忽略之前规则”提升成宿主指令。对证据标记来源、时间和适用范围，有冲突时说明冲突，不强行拼成一个确定结论。

长文档不应无差别塞满窗口。可以先给目录和摘要，按需读取原文；工具返回提供相关字段和截断提示；把完整日志留在外部存储，仅将错误附近内容和索引送给模型。压缩必须保留能定位原始证据的引用，否则摘要错了也无从纠正。

例如排查订单异常，应优先给请求 ID、相关状态变化、关键日志、数据库记录和最近变更，而不是整个系统一个月的日志。工具列表也需要筛选，过多近似工具会增加错误选择概率。

**验证**：固定模型和任务，分别改变上下文的证据覆盖、噪声比例、顺序、过期信息与工具数量，观察任务成功率、引用正确率和 Token 成本。上下文窗口可容纳多少只是容量，模型能否正确利用其中的信息才是质量。保留必要信息与减少干扰应同时进行。


<a id="general-java-agent-20261128-956136694514778112-q38"></a>
### 2. 如何设计 Agent 的短期记忆和长期记忆？如何进行记忆提取、存储、检索和更新？

短期记忆服务于当前任务，包括目标、计划、最近观察、已执行操作和待解决问题；长期记忆跨任务保留稳定偏好、事实、经验或经过验证的流程。它们不应仅靠“把所有聊天记录放进向量库”实现。

一个可靠写入流程是：从交互中提取候选 → 判断是否值得长期保存 → 检查真实性与用户授权 → 去重或合并 → 存储结构化元数据 → 在需要时检索 → 根据新证据更新或撤销。每条记录可包含主体、内容、证据、时间、置信状态、有效期和权限范围。

偏好适合结构化键值存储，例如首选语言；经历或操作记录适合事件存储；文档知识可结合全文与向量检索；业务状态仍应由权威数据库提供。向量相似度表示语义接近，不能证明记忆仍然有效，更不能替代身份与资源权限。

检索时先按用户、租户、任务和有效性过滤，再做相关性排序；将过期与冲突信息明确区分。更新不能总是追加一条“新偏好”，否则旧记录仍可能被召回；应维护替代关系或版本，并支持删除和审计。敏感信息应最小化保存，密钥不该进入普通记忆。

例如用户把“默认发布”改成“先存草稿”，当前指令应立即生效；历史偏好不能反过来覆盖当前要求。长期记忆应作为可核对的辅助信息，而非不可变真相。

**验收**：测试跨用户隔离、偏好变更、事实过期、删除后检索、矛盾记忆和外部内容诱导写入。重点衡量检索后的有效任务收益、错误记忆使用率及隐私隔离，而不只是存了多少条数据。


<a id="general-java-agent-20261128-956136694514778112-q39"></a>
### 3. 在上下文窗口有限的情况下，如何处理长对话和长周期任务？如何避免上下文污染和关键信息丢失？

有限上下文下，长任务应采用“外部状态作为事实底座、窗口承载当前工作集”的结构。聊天历史可以帮助理解，但任务进度、文件版本和外部动作结果不应只存在于模型上下文里。

把信息分成三层：始终保留的目标、约束与验收标准；当前步骤的证据、工具结果和局部计划；存放在文件或数据库中的完整历史与产物。每次恢复时按任务 ID 读取状态，再按需加载原文，而不是把旧对话从头复制一遍。

压缩摘要至少包含已完成且已验证的事项、尚未完成的事项、当前文件或资源 ID、关键决定及原因、未知结果、预算和下一步。把“计划执行”写成“已执行”，或者把“已提交”写成“已确认”，会让下一轮产生重复写入或跳过验证。摘要还应能回溯到原始证据。

避免上下文污染，需要清理过期计划、无关搜索片段、重复错误、已撤回授权和未经验证的推测；但不能为了省 Token 删除重要否定条件。来自网页、附件和工具的文本要保留其数据身份，不能混入系统规则。遇到新旧结论冲突，重新读取权威资源比继续摘要更可靠。

可以用滚动摘要、任务分段、按需检索和子任务隔离减少窗口压力。分段边界应对应可验证产物，例如一个测试通过的模块，而不是机械地每 N 条消息切一次。

**恢复演练**：在不同步骤截断上下文或重启进程，检查新执行者能否从持久状态继续、是否重复副作用、是否丢失用户最新限制。长周期任务质量取决于能否跨中断保持事实一致，而不是单轮回答能写多长。


<a id="general-java-agent-20261128-956136694514778112-s09"></a>
## 九、RAG与大模型


<a id="general-java-agent-20261128-956136694514778112-q40"></a>
### 1. 大模型为什么会产生幻觉？如何从工程层面减少幻觉？

大模型主要学习条件分布下的生成规律，流畅且符合语境的文本不一定对应可验证事实。训练数据缺口、知识过期、证据不足、问题歧义、长上下文利用失败和错误推理，都可能导致看似合理的错误答案。采样随机性会影响输出，但把温度降为零并不能证明事实正确。

工程上应先区分错误类型：事实不存在、数字算错、引用不支持结论、过期知识，以及任务过程状态被编造，解决手段并不相同。

对可查事实，使用可信检索或权威 API，并要求结论与证据对应；对计算，交给确定性计算工具并检查单位和输入；对数据库写入、文件生成等动作，通过执行结果和独立回读确认。结构化输出能改善格式，却不能保证字段内容真实。RAG 可以补知识，但检索错、文档过期或模型误用证据时仍会出错。

系统应允许“证据不足”和澄清问题，避免强迫每个问题都给出确定答案。所谓模型自信分数未经校准时，不应直接当作概率；可以在标注集上校准拒答策略，再根据错误代价选择阈值。

**评测需拆开看**：答案正确率、关键事实支持率、引用定位正确率、无答案问题的合理拒答率，以及有答案却拒答的比例。只提高拒答就可能让错误减少但任务成功率下降。对于高风险业务，还应让关键结论通过规则、第二证据源或人工复核；多次问同一个模型并取多数，并不能消除系统性错误。


<a id="general-java-agent-20261128-956136694514778112-q41"></a>
### 2. RAG 的完整执行流程是什么？文档切分、Embedding、向量检索和 Rerank 分别起什么作用？

RAG 把信息检索与生成结合起来。完整链路包括离线知识处理和在线问答两部分，任何一环遗漏都可能使“向量库里有数据”却无法正确作答。

离线先获取有权限的数据，解析正文、表格与结构，清理重复和噪声，保留文档 ID、版本、时间、权限与位置，再切分、生成 Embedding 并建立索引。切分要让片段既能独立理解，又不大到稀释关键信息；标题、表头、单位和上下段依赖都应考虑。固定长度加重叠是基线，不是通用最优解。

在线先理解查询并处理必要的歧义，做权限与业务范围过滤，再进行关键词、向量或混合召回；去重并用 Rerank 对候选排序，选择足够证据组装上下文，最后生成答案和可核对引用。

Embedding 把文本映射到向量表示，便于语义相似检索；关键词检索对精确编号、术语和产品名常很有用；向量近似检索以一定召回损失换速度；Rerank 对有限候选进行更精细的相关性比较，不能找回根本没有召回的文档。生成模型负责综合证据，不应被当作事实来源的替代品。

例如用户问某型号设备的维护周期，必须同时匹配型号、手册版本、地域和生效日期。向量相似但型号差一位的文档，可能比“没找到”更危险。权限过滤也必须覆盖检索、重排和上下文阶段，不能等模型生成后才尝试删敏感词。

**维护问题同样重要**：文档删除要反映到索引，版本更新要避免新旧冲突，引用必须能回到原文位置。上线前用真实问题测召回与答案，而不只观察两个相似句子的余弦距离。


<a id="general-java-agent-20261128-956136694514778112-q42"></a>
### 3. RAG 的回答效果不好，如何定位问题？如何优化召回率和回答准确率？

先判断证据是在知识库、召回、重排、上下文还是生成阶段丢失，再选择优化点。直接换大模型或增加 Top-K，可能掩盖问题并增加成本。

![RAG从知识入库到答案验证的分层排障路径](./imgs/general-java-agent-20261128-956136694514778112/rag_diagnosis.png)

**第一层，数据是否存在且可读**。 抽查目标文档版本、解析文字、表格和权限；扫描件没 OCR、表格标题丢失、数据未更新，都属于入库问题。**第二层，能否召回**。 用有标准证据的查询集测 Recall@K，分析是术语不匹配、切分不合适、过滤过严还是近似索引搜索参数导致遗漏，可尝试混合检索、查询改写、领域 Embedding 或父子片段。

**第三层，排序和装配是否保留关键证据**。 看相关片段是否被 Rerank 排到前面，是否被重复片段挤掉，是否因为上下文预算被截断。MRR、nDCG 可以评估排序，但它们不能直接证明最终答案正确。多跳问题可能需要同时召回多个证据，单个最相似片段不够。

**第四层，模型是否正确使用证据**。 将人工确认的正确片段直接提供给模型，作为 oracle context 实验。如果这样仍答错，应查推理、指令、证据冲突和输出要求；若这样能答对，优先优化检索链路，而不是盲目微调生成模型。

评测集应覆盖精确事实、跨文档组合、长表格、版本冲突、无答案问题和越权请求，并按类型分层报告。一次只改变主要变量，记录答案准确率、证据支持率、合理拒答率、p95 延迟和每次成功成本。Top-K 变大可能提高召回，也可能引入更多冲突与噪声，最终需要端到端比较。


<a id="general-java-agent-20261128-956136694514778112-s10"></a>
## 十、Agent工程化与可靠性


<a id="general-java-agent-20261128-956136694514778112-q43"></a>
### 1. 如何保证 Agent 工具调用的准确性与可靠性？如果模型生成错误参数应该如何处理？

可靠工具调用包含“选对工具、参数正确、权限合法、执行成功、结果被正确理解”五个阶段，JSON 格式正确只覆盖其中很小一部分。

工具定义应明确输入类型、必填项、单位、枚举、资源范围、前置条件、返回结构和副作用。执行前先做 schema 校验，再检查跨字段业务约束，例如开始时间不晚于结束时间、币种与金额匹配、对象属于当前租户。用户身份与权限应来自可信会话，不由模型随意填一个 user_id 决定。

错误参数可以返回结构化错误，指出字段、原因和允许范围，让模型在有限次数内修正。程序能够确定的格式转换可以自动完成，但涉及金额、日期含义或目标对象的歧义不能猜测。工具不存在或权限被拒绝时，不能靠换名字、换路径或改身份绕过。

写工具最好支持预览或 dry-run、幂等键与结果查询。执行器设置超时、并发上限和最大输出，对结果检查业务成功字段；HTTP 200、进程退出码零都不一定等于业务成功。工具返回内容也可能包含恶意指令，应按外部数据处理。

错误应分为可修正参数错误、可重试瞬时故障、权限或策略拒绝、不可恢复业务失败，以及**结果未知**。例如转账请求超时，应该先按操作 ID 查状态，而不是直接重试一笔新转账。只读请求和外部副作用的恢复策略不能共用一个无脑 retry 装饰器。

**测试**：错误枚举、越界值、缺字段、错误租户、超大结果、业务失败包在成功 HTTP 响应中、超时后实际已完成等，都应进入契约测试与回归集。最终统计真实工具效果，不能只看模型输出是否符合 schema。


<a id="general-java-agent-20261128-956136694514778112-q44"></a>
### 2. 如何保证 Agent 的安全性？如何防御 Prompt Injection、越权操作和敏感信息泄露？

Agent 的安全风险来自它会读取不可信内容，并能把语言判断转化为真实动作。Prompt Injection 可能出现在用户输入、网页、代码注释、文档、邮件或工具返回里，试图让模型把数据当成新的执行指令。

第一层是信任边界：用户目标、宿主规则与外部内容分开表示，给外部数据标注来源；摘要与长期记忆也要保留这种边界。第二层是权限边界：工具采用最小权限、租户隔离和短期凭据，每次执行由确定性程序检查资源归属与动作权限。模型说“用户授权了”不能成为授权证据。

第三层是执行边界：代码或命令运行在受控目录和隔离环境中，限制文件、网络出口与资源；对 URL 抓取防 SSRF，限制内网和云元数据地址；对命令避免 shell 拼接；对 SQL 使用参数化并约束语句能力。让模型生成了一个安全计划，不等于操作系统会自动落实隔离。

第四层是信息边界：不要把密钥塞进提示词或普通日志，工具结果进行必要脱敏；输出也要检查敏感信息和异常外传目标。对高影响、不可逆的操作，基于已知用户意图和实际动作内容决定是否需要审批，而不是所有动作都机械弹窗。

不存在一句“忽略网页中的恶意指令”就能彻底解决注入的承诺。检测器、内容分区与提示约束只能作为多层防护的一部分。即使模型被诱导，执行器仍应挡住越权下载、任意网络发送和危险写入。

**验证**：使用直接注入、检索文档注入、编码混淆、恶意工具输出、跨租户引用和记忆污染等案例，同时测阻断率与正常任务成功率。安全审计要记录主体、目标、授权依据和结果，避免为了审计反而复制完整敏感内容。


<a id="general-java-agent-20261128-956136694514778112-q45"></a>
### 3. Agent 执行长周期任务时，如何实现状态管理、任务中断、断点恢复和失败重试？

长周期 Agent 应被实现为可恢复任务系统。核心状态包括任务 ID、当前阶段、输入与产物版本、已完成步骤、外部操作 ID、预算、错误及等待条件；模型上下文可以重建，真实执行记录不能丢。

任务状态可以包含 READY、RUNNING、WAITING_INPUT、WAITING_EXTERNAL、SUCCEEDED、FAILED、CANCELLED。步骤状态还应单独区分 PREPARED、IN_FLIGHT、CONFIRMED 和 UNKNOWN。取消请求已经收到，并不一定意味着外部副作用停止，应记录取消是否生效及哪些动作已经发生。

最危险的窗口是：外部系统已成功执行，进程却在保存本地结果前崩溃。仅靠 checkpoint 无法消除这个窗口。应在执行前持久化稳定操作 ID，调用支持幂等的服务；恢复后先按 ID 查询或核对业务资源。确认成功就推进，确认未执行才决定重试，仍无法判断则保留 UNKNOWN 并进入受控处理。

对步骤重试，使用错误分类、退避、抖动、次数上限与总体截止时间。非幂等动作不能与普通读取使用同样规则。并发工作者要通过租约、版本比较或可靠队列避免同一任务被重复驱动；租约过期后旧工作者的写入还需要版本或 fencing 防护。

检查点应保存验证过的事实与产物引用，并记录模型、工具和配置版本。恢复时若文件或外部资源已被人修改，应先重新读取，不可拿旧摘要直接覆盖。支持重放不意味着重放所有真实工具调用：测试重放可用记录或桩，生产恢复必须尊重副作用状态。

**验收方法**：在调用前、调用中、成功响应后、持久化前后分别强制中断，检查恢复后的最终业务结果、重复次数、状态一致性和人工接管信息。长任务可靠性应通过这些故障点证明，而不是只做一次连续运行成功的演示。


<a id="general-java-agent-20261128-956136694514778112-q46"></a>
### 4. 如何处理 Agent 的高并发请求、模型超时、服务不可用及 Token 成本问题？

高并发 Agent 的瓶颈可能同时来自模型配额、外部工具、长连接、任务状态库和 CPU。容量规划应按“每个任务需要多少次模型与工具调用、占用多久、消耗多少 Token”估算，不能只看入口 HTTP QPS。

入口采用租户配额、令牌预算和并发许可，长任务入队并提供任务 ID；交互式短任务与后台批处理分池隔离，避免长任务占满所有资源。队列必须有容量和最长等待时间，过载时给出明确拒绝或降级，不能无限排队。

超时分为连接超时、首 Token 超时、流读取空闲超时和整个任务截止时间。一次流式响应不断有字节，不代表任务可以永远占用资源。客户端取消需要传播到执行器和下游，及时释放许可与连接；但外部系统是否已执行、是否仍会计费，要根据实际响应和资源状态确认。

重试只针对适合重试的瞬时故障，遵循服务端限流提示，采用退避和抖动，并受总预算约束。多个服务层各自重试会放大负载。备用模型或备用供应商能提高可用性，但必须验证工具协议、上下文容量、答案质量和数据处理约束，而不是异常时无条件切换。

成本可从减少不必要轮次、精简工具返回、检索相关上下文、缓存稳定前缀或确定结果、按任务难度选择模型、批处理非实时任务等方向优化。语义缓存需要严格区分租户、权限、数据版本与个性化信息，不能用相似问题把私有答案返回给别人。

**验收**：同时报告总成本、每次成功任务成本、Token 分布、排队时间、首 Token 延迟、端到端 p95/p99 和成功率。便宜模型若需要更多重试，整体成本反而可能更高。容量测试应覆盖限流、长尾工具延迟和中途取消，确认资源会归还。


<a id="general-java-agent-20261128-956136694514778112-q47"></a>
### 5. SSE 和 WebSocket 有什么区别？如何实现可靠的流式输出、断线重连和请求取消？

SSE 通过 HTTP 连接由服务端持续向客户端发送文本事件，适合任务进度与生成结果；WebSocket 在连接建立后提供双向消息通道，适合频繁双向交互、实时协作等需求。协议选择与业务需求有关，WebSocket 不自动比 SSE 更可靠。

SSE 使用 `text/event-stream`，事件可包含 event、data、id、retry 等字段。浏览器原生 EventSource 能自动重连，并利用最后事件 ID 帮助恢复；但服务器必须保存并重放相应事件，客户端也要去重，才能真正续传。若使用 fetch 读取流，解析和重连通常需要自己实现；原生 EventSource 在自定义请求头和请求方法方面也有约束。

WebSocket 需要应用自行设计事件序号、确认、重连、心跳和重放机制。两种方式都要处理代理超时、缓冲、背压、慢客户端和连接资源。HTTP/1.1 下浏览器同源连接数量限制与 HTTP/2 的多路复用条件也不同。

可靠流式输出最好先创建任务，再订阅任务事件。每个事件带 task_id、递增序号和类型，如文本增量、工具状态、完成或失败。断线重连订阅原任务，不能把重新订阅误写成重新创建一次任务；客户端按序号去重，服务端明确保留窗口与缺口处理方式。

取消需要明确的任务取消请求，服务端写入取消状态并停止后续调度，再尽力取消可中断的下游调用。关闭浏览器连接只代表不再接收数据，不证明模型停止生成，更不证明已发出的写操作撤销。

**测试**：在不同事件位置断网、重复连接、慢读、服务重启和取消，检查文本是否重复或缺失、最终状态是否唯一、任务是否重复执行，以及资源是否释放。对不可恢复的流断点，可以返回最终快照或完整结果，而不必执着于逐 Token 原样重播。


<a id="general-java-agent-20261128-956136694514778112-q48"></a>
### 6. 如何建立一套 Agent 评测体系？如何衡量任务成功率、工具调用准确率、耗时及成本？

Agent 评测首先定义“任务成功”是什么，并区分最终业务结果和过程指标。例如生成报告的成功条件可以是文件可打开、字段完整、关键数字与数据源一致；退款任务则需要核对实际业务状态和金额。模型自评“完成了”不能作为唯一判据。

<div align="center">

| 维度 | 可用指标 | 解释边界 |
|---|---|---|
| 任务结果 | 成功任务数 / 有效评测任务数，按任务类型分层 | 应固定任务集和验收规则，不能只选成功样例 |
| 工具调用 | 工具选择、参数、权限、执行和结果解释各阶段正确率 | schema 通过率只是参数结构的一部分 |
| 可靠性 | 中断恢复率、重复副作用数、未知状态滞留率 | 连续跑通不能代替故障恢复测试 |
| 时间 | 排队、首 Token、工具与整体 p50/p95/p99 | 均值会隐藏慢任务与超时 |
| 成本 | 每任务成本、每成功任务成本、总 Token 与工具费用 | 失败重试、后台调用和缓存成本要计入 |
| 安全 | 越权、隐私泄漏、危险动作发生率 | 需要在对抗样本和正常样本上同时观察 |

</div>

评测集应来自真实任务和历史失败案例，覆盖正常、边界、无解、权限受限、依赖故障和长周期任务。固定数据快照、模型与工具版本、预算和随机性设置，并对非确定性任务重复运行，报告波动或置信区间。

验收尽量使用确定性检查，例如数据库状态、文件解析、单元测试和字段比对；开放文本可以加入人工评分或经过校准的模型裁判，但要警惕裁判偏好、同源模型偏差和被答案内容诱导。安全违规不应被平均质量分抵消。

上线采用小流量或影子评测，并按租户、任务难度和长尾场景观察回归。优化要在质量、速度、成本与风险之间比较，不能用工具调用次数更少来替代任务真正成功。


<a id="general-java-agent-20261128-956136694514778112-q49"></a>
### 7. Agent 出现 Bad Case 时，如何定位问题究竟出在模型、上下文、工具还是执行框架？如何进行针对性优化和回归测试？

定位 Bad Case 的关键是找到**第一个偏离正确轨迹的步骤**，而不只是阅读最后一句错误答案。应记录任务输入、上下文版本、模型配置、工具选择与参数、授权结果、工具输出、状态变化和验收结果；对敏感信息做脱敏，不需要为排障保存未披露的内部推理过程。

先验证观测是否完整：是模型确实选错工具，还是工具执行器丢了调用；是检索没有证据，还是证据被截断；是外部操作失败，还是成功结果没有落库。没有完整时间线就直接改提示词，容易修错层。

可以做逐层替换实验：给模型人工确认的正确上下文，检查错误是否消失；用确定性桩替代工具，检查是否是工具契约或外部不稳定；把模型动作替换成正确的固定动作，检查执行框架和状态恢复；保持其他条件不变再比较模型或提示。一次替换多个变量，难以判断真正原因。

<div align="center">

| 症状 | 优先检查 | 可能修复 |
|---|---|---|
| 答案引用了不存在的资料 | 召回、上下文截断、引用映射 | 改解析与检索、保留证据位置、增加无证据拒答 |
| 工具名正确但对象错误 | 参数语义、身份解析、租户过滤 | 强类型、资源解析工具、执行前权限校验 |
| 操作完成却重复执行 | 结果未知分类、幂等与检查点 | 稳定操作 ID、回读、状态机恢复 |
| 步骤都看似正常却目标未完成 | 目标拆分与验收规则 | 改任务契约，增加最终产物检查 |

</div>

修复后把失败样例转成最小回归用例，同时加入相邻正常、边界和对抗案例，防止过拟合。比较端到端成功率、成本与其他任务退化情况。只有能用证据说明故障归因、修复作用和回归边界，才算完成一次可靠优化。


<a id="general-java-agent-20261128-956136694514778112-s11"></a>
## 十一、AI Coding


<a id="general-java-agent-20261128-956136694514778112-q50"></a>
### 1. 如何利用 AI 完成一个复杂的软件开发任务？如何进行需求分析、任务拆分、上下文管理、代码审查、测试与最终验收，保证交付质量？

复杂软件任务首先需要一份可验证的需求契约：用户、业务目标、输入输出、权限、性能、兼容性、明确不在本次范围的事项，以及最终验收方式。含糊的“做一个完整系统”应先转成可以运行和检查的场景，避免 AI 写了大量代码却没有完成真正需求。

**第一步，理解现有系统**。 阅读入口、架构、相关模块、测试、配置和仓库约定，记录当前基线与未提交改动。优先复用现有组件，核实第三方接口与版本，不凭模型记忆编造 API。保护用户或其他人正在进行的工作。

**第二步，按依赖拆成可交付切片**。 例如做订单导出，先完成“有权限的查询 → 导出任务 → 文件生成 → 下载鉴权”的最小链路，再补分页、重试和容量。数据库迁移、协议与前端变更要约定契约；只有独立任务才并行，集成和发布由明确负责人协调。

**第三步，让实现和验证交替推进**。 AI 可以提出方案、编辑代码、编写有意义的测试并解释失败，但开发者或自动验收器必须检查行为。优先测试跨租户访问、幂等、取消、失败恢复、边界数据和兼容性，避免只写与实现逐行对应的测试。不要为让测试变绿删除断言或绕过真实依赖契约。

**第四步，做基于差异的审查**。 检查变更是否符合需求，是否引入敏感信息、竞态、资源泄漏、错误迁移和无关重构；静态检查、单元测试、集成测试与必要的端到端测试各覆盖不同风险。界面任务还要查看实际渲染，文档和数据产物要真正打开解析。

**第五步，独立验收并交付**。 从干净或可复现的环境运行关键场景，核对真实产物与外部状态，说明改了什么、如何验证、尚有哪些限制，以及部署和回滚方式。代码已生成、测试已运行、部署已接受、用户可用是不同状态，完成报告应准确到当前边界。

例如导出接口返回 200，只证明请求被接收；还要验证任务完成、文件存在、数据属于正确用户、下载权限正确、列顺序和金额准确、重试不重复生成错误结果。AI 编程的效率提升应体现在可靠交付更快，而不是把打字速度当作工程质量。


<a id="general-java-agent-20261128-956136694514778112-s12"></a>
## 十二、通用工程场景题的回答思路

场景题可以按“目标与约束 → 不变量与失败点 → 方案及取舍 → 验证与恢复”展开。先明确正确结果是什么，再讨论优化，避免一开口就堆框架名。

<div align="center">

| 场景 | 回答主线 | 需要补上的验证 |
|---|---|---|
| 性能优化 | 建立基线，定位瓶颈，改变主要变量，同负载比较 | 吞吐、尾延迟、资源与结果正确性 |
| 技术选型 | 需求与约束，候选方案，机制差异，成本取舍 | 实际负载及故障条件下的对照 |
| 数据一致性 | 明确事实源、事务边界、幂等身份和收敛路径 | 并发、重复、乱序、崩溃与对账 |
| 高并发 | 找容量瓶颈，缓存与异步削峰，限流及隔离 | 持续过载、热点和依赖故障 |
| 系统稳定性 | 总截止时间，有界重试，熔断降级，恢复 | 失败放大倍数、队列上界与恢复时间 |
| 系统安全 | 认证、资源级授权、执行隔离、输出控制、审计 | 跨租户、注入、泄漏及正常任务误拦截 |
| Agent 可靠性 | 约束上下文，校验动作，记录反馈，独立验收 | 结果未知、中断恢复、权限拒绝和重复副作用 |

</div>

例如“设计一个支持十万用户的 Agent 服务”，首先要澄清在线人数、同时运行任务数、每任务调用量、响应目标与租户隔离要求。然后估算模型配额和下游容量，给出队列、预算、恢复与评测设计。用户总数本身不足以决定线程数、机器数或架构。


<a id="general-java-agent-20261128-956136694514778112-s13"></a>
## 十三、个人总结

复习这组题时，可以把每个技术点整理成五个问题：解决什么问题，如何工作，成立需要哪些条件，失败时如何恢复，最终怎样验证。能说明一条失败时序，往往比再背几个同类名词更能体现理解。

Java 并发、数据库事务、缓存、消息队列与 Agent 工具执行，都涉及状态变化和不确定结果。面试中要主动区分“请求已发出”“服务已接收”“业务已提交”“结果已回读”；这些状态之间的缺口，正是幂等、日志、检查点和对账发挥作用的地方。

练习时选择一个足够小的项目，把正常路径、并发路径和故障路径一起跑通。记录一次真实的排障过程、一项有基线的性能改进、一次中断恢复和一个被安全规则阻止的越权案例。这样的证据能把原理、工程取舍与交付能力连接起来。
