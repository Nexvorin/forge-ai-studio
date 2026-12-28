const { contextBridge, ipcRenderer } = require('electron')
contextBridge.exposeInMainWorld('startup', {
  listen: callback => {
    if (typeof callback !== 'function') return
    ipcRenderer.on('boot:state', (_event, data) => callback(data))
    ipcRenderer.send('boot:listening')
  },
  finished: () => ipcRenderer.send('boot:finish'),
  skip: () => ipcRenderer.send('boot:skip'),
})
